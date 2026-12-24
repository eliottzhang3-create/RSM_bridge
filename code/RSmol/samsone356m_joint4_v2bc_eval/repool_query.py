"""Original Question/option BODY ownership; exclude labels/cue/generated suffix."""
import re
from samsone_stage1 import common

POLICY='original_prompt_question_option_bodies_native_bpe_v1'


def characters(sample):
    question,choices=sample['question'],sample['choices']
    if not isinstance(question,str) or not 2<=len(choices)<=11 or any(not isinstance(c,str) for c in choices):
        raise ValueError('original structured Question and2..11 choices required')
    value=question.strip();owners=[-1]*len(value)
    for i,choice in enumerate(choices):
        label=' '+chr(97+i)+') ';body=choice.strip()
        value+=label+body;owners.extend([-2]*len(label)+[i]*len(body))
    value=value.rstrip();owners=owners[:len(value)]
    if value!=sample['prompt']:raise ValueError('original structured prompt differs')
    chars=[];labels=[]
    for char,owner in zip(value,owners):
        chars.extend(char.lower());labels.extend([owner]*len(char.lower()))
    value=''.join(chars)
    for pattern,replacement in ((r'[^\x00-\x7F]',''),(r'\s{4,}',' '),(r'-{3,}','-'),(r'#{3,}','#')):
        parts=[];mapped=[];cursor=0
        for match in re.finditer(pattern,value):
            parts.append(value[cursor:match.start()]);mapped.extend(labels[cursor:match.start()])
            touched=set(labels[match.start():match.end()]);parts.append(replacement)
            mapped.extend([next(iter(touched)) if len(touched)==1 else -2]*len(replacement));cursor=match.end()
        parts.append(value[cursor:]);mapped.extend(labels[cursor:]);value=''.join(parts);labels=mapped
    return value+' answer: ',labels+[-2]*len(' answer: ')


def describe(instance,sample):
    value,owners=characters(sample)
    if value!=instance._normalise_prompt(sample['prompt'])+' answer: ':raise ValueError('native query normalization differs')
    encoded=instance.model.text_model.tokenizer(value,return_offsets_mapping=True)
    mapped=[instance._original_to_pruned_token_id[t] for t in encoded['input_ids']]
    if mapped!=instance._tokenize(value)['input_ids'][0].cpu().tolist():raise ValueError('whole prompt BPE differs')
    regions=[]
    for left,right in encoded['offset_mapping']:
        if not 0<=left<right<=len(value):raise ValueError('invalid native offsets')
        touched={owners[i] for i in range(left,right) if not value[i].isspace() and owners[i]>=-1}
        if len(touched)>1:raise ValueError('BPE crosses two query regions')
        regions.append(next(iter(touched)) if touched else -2)
    return dict(policy=POLICY,option_ids=regions,sha256=common.sha(regions))


def validate(description,sample,prompt_tokens):
    ids=description.get('option_ids') if isinstance(description,dict) else None
    if (not isinstance(ids,list) or len(ids)!=len(prompt_tokens) or description.get('policy')!=POLICY
            or description.get('sha256')!=common.sha(ids)
            or any(type(i) is not int or not -2<=i<len(sample['choices']) for i in ids)):
        raise ValueError('saved Question/body query ownership differs')
