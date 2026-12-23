"""Gold-blind original benchmark option ownership through actual inference BPE."""
import re
from samsone_stage1 import common

POLICY='original_prompt_body_last_nonblank_native_bpe_v1'


def characters(sample,body_only=False):
    question,choices=sample['question'],sample['choices']
    if not isinstance(question,str) or not 2<=len(choices)<=11 or any(not isinstance(c,str) for c in choices):
        raise ValueError('original structured question and2..11 string choices required')
    value=question.strip();owners=[-1]*len(value)
    for i,choice in enumerate(choices):
        label=f'{chr(97+i)}) ';body=choice.strip();part=label+body
        value+=' '+part;owners.extend([-1]+([-1] if body_only else [i])*len(label)+[i]*len(body))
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
    body_value,body_owners=characters(sample,body_only=True)
    if body_value!=value:raise ValueError('body ownership changed normalized prompt')
    bodies=[]
    for j,(left,right) in enumerate(tokens['offset_mapping']):
        touched={body_owners[k] for k in range(left,right) if not value[k].isspace() and body_owners[k]>=0}
        if len(touched)>1:raise ValueError('BPE crosses two option bodies')
        owner=next(iter(touched)) if touched else -1
        if owner>=0 and result[j]!=owner:raise ValueError('body token belongs to different original option')
        bodies.append(owner)
    ends=[max((j for j,owner in enumerate(bodies) if owner==i),default=-1) for i in range(len(sample['choices']))]
    value=dict(policy=POLICY,option_ids=result,body_token_ids=bodies,body_end_positions=ends)
    value['sha256']=common.sha(value)
    return value


def fingerprint(records):
    return common.sha([dict(id=sample_id,query=description) for sample_id,description in records])


def validate(description,sample,prompt_tokens):
    fields={'policy','option_ids','body_token_ids','body_end_positions','sha256'}
    if not isinstance(description,dict) or set(description)!=fields:raise ValueError('saved body-last query fields differ')
    ids,bodies,ends=(description[k] for k in ('option_ids','body_token_ids','body_end_positions'))
    if (not isinstance(ids,list) or len(ids)!=len(prompt_tokens) or not isinstance(bodies,list) or len(bodies)!=len(ids)
            or not isinstance(ends,list) or len(ends)!=len(sample['choices'])
            or description['policy']!=POLICY or description['sha256']!=common.sha({k:v for k,v in description.items() if k!='sha256'})
            or any(type(i) is not int or not -1<=i<len(sample['choices']) for i in ids+bodies)
            or any(i not in ids for i in range(len(sample['choices'])))
            or any(b>=0 and b!=i for i,b in zip(ids,bodies))
            or any(type(n) is not int for n in ends)
            or ends!=[max((j for j,b in enumerate(bodies) if b==i),default=-1) for i in range(len(ends))]
            or len(set(n for n in ends if n>=0))!=sum(n>=0 for n in ends)):
        raise ValueError('saved original body-last ownership/endpoint/SHA differs')
