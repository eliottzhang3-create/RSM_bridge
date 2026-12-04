"""Original cohort metadata, retokenized with the actual Eureka chat template."""
import copy
import json
import random
import re
from collections import Counter
from . import config, storage, audio
from eureka_audio import common, assets

PLACEHOLDER = '<|audio_start|><|audio_pad|><|audio_end|>'

def token_contract(processor, prompt, labels):
    tok=processor.tokenizer
    messages=[{'role':'user','content':[
        {'type':'audio_url','audio_url':{'url':'frozen_audio.wav'}}, {'type':'text','text':prompt}]}]
    text=processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=False,enable_thinking=False)
    if text.count(PLACEHOLDER)!=1: raise ValueError('expected one native audio placeholder')
    before,after=text.split(PLACEHOLDER)
    parts=[tok.encode(x,add_special_tokens=False) for x in (before,after)]
    targets=[]
    prefix=tok.encode(text,add_special_tokens=False)
    for label in labels:
        ids=tok.encode(label,add_special_tokens=False)
        if (len(ids)!=1 or ids[0] in tok.all_special_ids or not 0<=ids[0]<common.TOKENIZER_SIZE
                or tok.encode(text+label,add_special_tokens=False)!=prefix+ids
                or tok.encode(after+label,add_special_tokens=False)!=parts[1]+ids):
            raise ValueError(f'candidate is not one prefix-preserving ordinary token: {label}')
        targets.append(ids[0])
    if len(targets)!=len(set(targets)): raise ValueError('duplicate target token IDs')
    return dict(template_text=text,template_parts_ids=parts,candidate_token_ids=targets)

def body(text):
    return re.sub(r'^\s*(?:\([A-Za-z]\)|[A-Za-z][).])\s*','',text,count=1).strip()

def original_reason(row, category):
    raw=row.get('original_record')
    if not isinstance(raw,dict) or not isinstance(raw.get('input'),str):
        raise ValueError('ReasonAQA requires original_record, never the lowercased legacy prompt')
    if raw.get('filepath2','').strip(): raise ValueError('fixed cohort unexpectedly contains two recordings')
    if category=='clotho_aqa_yesno': return raw['input'].strip(),['yes','no']
    text=raw['input'];matches=list(re.finditer(r'(?<!\S)([a-dA-D])\)\s+',text))
    if [m[1].lower() for m in matches]!=list('abcd'): raise ValueError('ambiguous original ABCD boundaries')
    question=text[:matches[0].start()].strip()
    choices=[text[m.end():matches[i+1].start() if i+1<len(matches) else len(text)].strip() for i,m in enumerate(matches)]
    return question,choices

def convert(row,index,task,processor):
    category=row.get('category','')
    if task=='reasonaqa': question,choices=original_reason(row,category)
    else:
        question=row.get('question_original');choices=row.get('choices_original')
        if not isinstance(question,str) or not isinstance(choices,list):
            raise ValueError('source must retain original question/choices')
        choices=[body(c) if isinstance(c,str) else '' for c in choices]
    valid=list(row.get('choice_valid_mask',[bool(c) for c in choices]))
    gold=row.get('gold_index');n=len(choices)
    if (not question.strip() or not 2<=n<=26 or len(valid)!=n or sum(valid)<2
            or any(type(v) is not bool or v!=bool(c) for v,c in zip(valid,choices))
            or gold is not None and (type(gold) is not int or not 0<=gold<n or not valid[gold])):
        raise ValueError('invalid original question, option slots or GT')
    yesno=task=='reasonaqa' and category=='clotho_aqa_yesno'
    labels=['yes','no'] if yesno else [chr(97+i) for i in range(n)]
    base=question.strip() if yesno else question.strip()+' '+' '.join(f'{c}) {s}' for c,s in zip(labels,choices))
    prompt=base+'\n'+(config.YESNO_CUE if yesno else config.MCQ_CUE)
    if any(t in prompt for t in ('<|im_start|>','<|im_end|>','<|audio_pad|>','<|endoftext|>')):
        raise ValueError('source embeds model control tokens')
    if task=='mmau':
        mapping=json.loads((config.PACKAGE/'mmau_mapping.json').read_text(encoding='utf-8'))
        lookup={name:group for group,part in mapping['groups'].items() for name in part['subcategories']}
        group=lookup[row['sub_category']]
    else: group=category
    return dict(index=index,key=row.get('key',row.get('id')),id=str(row['id']),dataset=task,
        category=category,group=group,question_original=question,choice_bodies=choices,
        choice_valid_mask=valid,gold_index=gold,candidate_labels=labels,prompt=prompt,
        audio_ref=copy.deepcopy(row['audio_ref']),source_record_sha256=storage.object_sha(row),
        **token_contract(processor,prompt,labels))

def validate(value):
    storage.verify_seal(value,'manifest_sha256')
    records=value['records'];task=value['task']
    if (value['schema']!=config.SCHEMA or value['protocol']!=config.input_protocol(task)
            or len(records)!=config.rows(task) or [r['index'] for r in records]!=list(range(len(records)))
            or len({r['key'] for r in records})!=len(records)):
        raise ValueError('analysis cohort schema/order/coverage differs')
    counts=dict(Counter(r['group'] for r in records))
    if task in config.GROUPS and counts!=config.GROUPS[task]: raise ValueError('original benchmark groups differ')
    if task=='reasonaqa' and set(counts)!=set(config.REASON_GROUPS): raise ValueError('original ReasonAQA groups differ')
    order=list(range(len(records)));random.Random(config.SEED).shuffle(order)
    if value['shuffle_order']!=order: raise ValueError('fixed seed1234 permutation differs')
    for r in records:
        n=len(r['candidate_labels']);gold=r['gold_index'];valid=r['choice_valid_mask']
        if (len(valid)!=n or len(r['candidate_token_ids'])!=n or len(set(r['candidate_token_ids']))!=n
                or any(type(i) is not int or not 0<=i<common.TOKENIZER_SIZE for i in r['candidate_token_ids'])
                or any(type(v) is not bool for v in valid) or sum(valid)<2
                or gold is not None and (type(gold) is not int or not 0<=gold<n or not valid[gold])
                or not r['template_parts_ids'][1] or not r['audio_source_sha256']):
            raise ValueError('invalid frozen candidates/template/audio')
    return value

def ensure(a):
    common.offline()
    processor=assets.processor_check(a.model_dir)
    source_digest=common.file_sha(a.source_manifest)
    source=storage.read_json(a.source_manifest)
    if 'manifest_sha256' in source: storage.verify_seal(source,'manifest_sha256')
    elif 'sha256' in source: storage.verify_seal(source)
    else: raise ValueError('source manifest is not sealed')
    rows=source['records']
    if len(rows)!=config.rows(a.task): raise ValueError('source is not the required complete original cohort')
    records=[convert(r,i,a.task,processor) for i,r in enumerate(rows)]
    try:
        audio.prepare_selected_rows(records)
        for record in records: record['audio_source_sha256']=audio.resolved(record)[1]
    finally: audio.clear_selected_rows()
    order=list(range(len(records)));random.Random(config.SEED).shuffle(order)
    value=storage.seal(dict(schema=config.SCHEMA,task=a.task,protocol=config.input_protocol(a.task),
        source_path=str(a.source_manifest),source_sha256=source_digest,
        tokenizer_files={name:common.file_sha(a.model_dir/name) for name in
            ('tokenizer.json','tokenizer_config.json','chat_template.json')},records=records,shuffle_order=order),'manifest_sha256')
    validate(value)
    if common.file_sha(a.source_manifest)!=source_digest: raise ValueError('source manifest changed during preparation')
    with storage.output_lock(a.manifest.parent):
        if a.manifest.exists():
            if validate(storage.read_json(a.manifest))!=value: raise ValueError('frozen Eureka inputs changed; use a new manifest/output')
        else: storage.write_json(a.manifest,value)
    return value
