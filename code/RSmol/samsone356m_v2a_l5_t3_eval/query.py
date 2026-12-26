"""Gold-blind original benchmark option ownership through actual inference BPE."""
import re
from samsone_stage1 import common

POLICY='original_prompt_label_body_native_bpe_v1'


def characters(sample):
    question,choices=sample['question'],sample['choices']
    if not isinstance(question,str) or not 2<=len(choices)<=11 or any(not isinstance(c,str) for c in choices):
        raise ValueError('original structured question and2..11 string choices required')
    value=question.strip();owners=[-1]*len(value)
    for i,choice in enumerate(choices):
        part=f'{chr(97+i)}) {choice.strip()}'
        value+=' '+part;owners.extend([-1]+[i]*len(part))
    # The existing benchmark prompt builder strips only the final outer spaces.
    trimmed=value.rstrip();owners=owners[:len(trimmed)];value=trimmed
    if value!=sample['prompt']:raise ValueError('structured original choices do not reproduce benchmark prompt')
    lowered=[];labels=[]
    for char,owner in zip(value,owners):
        lowered.extend(char.lower());labels.extend([owner]*len(char.lower()))
    value=''.join(lowered)
    # Native inference removes Unicode BEFORE collapsing whitespace. The
    # training encoder has a different order; do not change benchmark tokens.
    for pattern,replacement in ((r'[^\x00-\x7F]',''),(r'\s{4,}',' '),(r'-{3,}','-'),(r'#{3,}','#')):
        pieces=[];result=[];cursor=0
        for match in re.finditer(pattern,value):
            pieces.append(value[cursor:match.start()]);result.extend(labels[cursor:match.start()])
            touched=set(labels[match.start():match.end()])
            pieces.append(replacement);result.extend([next(iter(touched)) if len(touched)==1 else -1]*len(replacement))
            cursor=match.end()
        pieces.append(value[cursor:]);result.extend(labels[cursor:]);value=''.join(pieces);labels=result
    cue=' answer: '
    return value+cue,labels+[-1]*len(cue)


def describe(instance,sample):
    value,owners=characters(sample)
    if value!=instance._normalise_prompt(sample['prompt'])+' answer: ':raise ValueError('actual native normalization differs')
    tokens=instance.model.text_model.tokenizer(value,return_offsets_mapping=True)
    mapped=[instance._original_to_pruned_token_id[t] for t in tokens['input_ids']]
    actual=instance._tokenize(value)['input_ids'][0].cpu().tolist()
    if mapped!=actual:raise ValueError('full prompt BPE/offset tokenization differs')
    result=[]
    for start,end in tokens['offset_mapping']:
        if not 0<=start<end<=len(value):raise ValueError('nonempty original prompt token offsets required')
        nonspace={owners[k] for k in range(start,end) if not value[k].isspace()}
        if len(nonspace)>1:raise ValueError('BPE crosses option/non-option or original-slot boundary')
        touched=nonspace or set(owners[start:end])
        result.append(next(iter(touched)) if len(touched)==1 else -1)
    if any(i not in result for i in range(len(sample['choices']))):raise ValueError('every original option label needs query tokens')
    return dict(policy=POLICY,option_ids=result,sha256=common.sha(result))


def fingerprint(records):
    return common.sha([dict(id=sample_id,option_ids=description['option_ids']) for sample_id,description in records])


def validate(description,sample,prompt_tokens):
    ids=description.get('option_ids') if isinstance(description,dict) else None
    if (not isinstance(ids,list) or len(ids)!=len(prompt_tokens)
            or description.get('policy')!=POLICY or description.get('sha256')!=common.sha(ids)
            or any(type(i) is not int or not -1<=i<len(sample['choices']) for i in ids)
            or any(i not in ids for i in range(len(sample['choices'])))):
        raise ValueError('saved original option-token ownership differs')
