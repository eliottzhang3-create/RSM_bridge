"""Read old cohorts as immutable metadata; retokenize only with native Samsone."""
import contextlib
import copy
import hashlib
import io
import random
import tempfile
from collections import Counter
from pathlib import Path
from samsone_stage1 import common
from . import native_config as config, storage


def targets(tokenizer,mapping,labels):
    encoded=[tokenizer.encode(label,add_special_tokens=False) for label in labels]
    if any(len(ids)!=1 or ids[0] in tokenizer.all_special_ids or ids[0] not in mapping for ids in encoded):
        raise ValueError(f'each target must be one retained ordinary token: {labels}')
    result=[mapping[ids[0]] for ids in encoded]
    if len(set(result))!=len(result):raise ValueError('target token IDs must be distinct')
    return result


def mapping_groups():
    import json
    value=json.loads((config.PACKAGE/'mmau_mapping.json').read_text(encoding='utf-8'))
    result={name:group for group,body in value['groups'].items() for name in body['subcategories']}
    if len(result)!=27:raise ValueError('expected original 27-subcategory map')
    return result


def convert(row,index,task,tokenizer,mapping,normalize):
    value=copy.deepcopy(row)
    base=value.get('source_prompt',value.get('prompt'))
    if not isinstance(base,str):raise ValueError('frozen source lacks the original question/options prompt')
    suffix=' <|endoftext|>'
    if base.endswith(suffix):base=base[:-len(suffix)]
    if '<|endoftext|>' in base:raise ValueError('unexpected source EOT inside question')
    bodies=list(value['choice_bodies'])
    valid=list(value.get('choice_valid_mask',[True]*len(bodies)))
    category=value.get('category','')
    yesno=task=='reasonaqa' and category=='clotho_aqa_yesno'
    labels=['yes','no'] if yesno else [chr(97+i) for i in range(len(bodies))]
    gold=value.get('gold_index')
    if (not 2<=len(bodies)<=26 or len(valid)!=len(bodies) or sum(valid)<2
            or any(type(v) is not bool for v in valid)
            or gold is not None and (type(gold) is not int or not 0<=gold<len(valid) or not valid[gold])):
        raise ValueError('invalid original option/GT slots')
    group=(value['dataset'] if task=='calibration' else
           mapping_groups()[value['sub_category']] if task=='mmau' else category)
    normalized=normalize(base)+' answer: '
    original_ids=tokenizer.encode(normalized,add_special_tokens=True)
    if any(i not in mapping for i in original_ids):raise ValueError('prompt contains a pruned-out token')
    return dict(index=index,key=value.get('key',value.get('id')),id=str(value['id']),dataset=value.get('dataset',task),
                group=group,category=category,base_prompt=base,prompt_normalized=normalized,
                prompt_original_ids=original_ids,prompt_ids=[mapping[i] for i in original_ids],
                candidate_labels=labels,candidate_token_ids=targets(tokenizer,mapping,labels),
                choice_bodies=bodies,choice_valid_mask=valid,gold_index=gold,
                audio_ref=copy.deepcopy(value['audio_ref']),source_record_sha256=storage.object_sha(row))


def payload(record):
    # Only the encoded payload resolver is reused. Never call its fixed20 decoder.
    from mizar_layer_pair_search.audio import payload as resolve
    source,audit=resolve(record['audio_ref'])
    if isinstance(source,tuple):
        import numpy as np
        samples,rate=source;array=np.asarray(samples,dtype=np.float32)
        if array.ndim!=1 or not len(array) or not np.isfinite(array).all() or rate<=0:raise ValueError('bad embedded mono array')
        digest=hashlib.sha256(str(rate).encode()+array.tobytes()).hexdigest()
    else:
        digest=audit['audio_source_sha256']
    return source,digest


@contextlib.contextmanager
def prepared(records):
    from mizar_layer_pair_search.audio import prepare_selected_rows,clear_selected_rows
    try:
        prepare_selected_rows(records)
        yield
    finally:clear_selected_rows()


@contextlib.contextmanager
def paths(record):
    source,digest=payload(record)
    if digest!=record['audio_source_sha256']:raise ValueError('audio changed since native input freeze')
    if isinstance(source,Path):yield [source]
    else:
        with tempfile.TemporaryDirectory(prefix='samsone356m_angular_audio_') as temp:
            path=Path(temp)/'source.wav'
            if isinstance(source,tuple):
                import soundfile as sf
                sf.write(path,source[0],source[1],subtype='FLOAT')
            else:path.write_bytes(source.getvalue())
            yield [path]


def validate(value):
    storage.verify_seal(value,'manifest_sha256')
    task=value['task'];records=value['records']
    method=value['protocol']['method']
    if value.get('schema')!=config.SCHEMA or value['protocol']!=config.protocol(method,task):raise ValueError('native manifest protocol differs')
    if len(records)!=config.rows(task) or [r['index'] for r in records]!=list(range(len(records))) or len({r['key'] for r in records})!=len(records):
        raise ValueError('frozen cohort coverage/order differs')
    counts=dict(Counter(r['group'] for r in records))
    if task in config.GROUPS and counts!=config.GROUPS[task]:raise ValueError(f'original group counts differ: {counts}')
    if task=='reasonaqa' and not set(counts)<=set(config.REASON_GROUPS):raise ValueError('unknown ReasonAQA source')
    order=list(range(len(records)))
    if method=='tracing':random.Random(config.SEED).shuffle(order)
    if value['shuffle_order']!=order:raise ValueError('frozen shuffle/order differs')
    for r in records:
        if (not r['prompt_ids'] or 0 in r['prompt_original_ids'] or not r['prompt_normalized'].endswith(' answer: ')
                or len(r['candidate_token_ids'])!=len(r['candidate_labels']) or not r['audio_source_sha256']
                or len(r['prompt_ids'])!=len(r['prompt_original_ids'])):
            raise ValueError('invalid native no-EOT prompt/targets')
    return value


def ensure(a):
    import json
    common.offline();common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone_stage1.runtime import tokenizer_contract
    tokenizer=AutoTokenizer.from_pretrained(a.text_model_dir,local_files_only=True)
    token_audit=tokenizer_contract(tokenizer)
    mapping={int(v):int(k) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    source=storage.read_json(a.source_manifest)
    if 'manifest_sha256' in source:storage.verify_seal(source,'manifest_sha256')
    rows=source['records']
    if len(rows)!=config.rows(a.task):raise ValueError('source is not the required frozen 100/1000/5000 cohort')
    source_sha=common.file_sha(a.source_manifest)
    with storage.output_lock(a.manifest.parent):
        if a.manifest.is_file():
            value=validate(storage.read_json(a.manifest))
            if value['source_sha256']!=source_sha or value['tokenizer']!=token_audit or value['protocol']!=config.protocol(a.method,a.task):
                raise ValueError('native input manifest identity changed; use a new manifest/output')
            with prepared(value['records']):
                for record in value['records']:
                    if payload(record)[1]!=record['audio_source_sha256']:raise ValueError('frozen input audio changed')
            return value
        records=[convert(r,i,a.task,tokenizer,mapping,Samsone356M._normalise_prompt) for i,r in enumerate(rows)]
        with prepared(records):
            for record in records:record['audio_source_sha256']=payload(record)[1]
        order=list(range(len(records)))
        if a.method=='tracing':random.Random(config.SEED).shuffle(order)
        value=storage.seal(dict(schema=config.SCHEMA,task=a.task,protocol=config.protocol(a.method,a.task),
                               source_sha256=source_sha,source_path=str(a.source_manifest),tokenizer=token_audit,
                               records=records,shuffle_order=order),'manifest_sha256')
        validate(value);storage.write_json(a.manifest,value)
        return value


def main(argv=None):
    from . import arguments
    a=arguments.parse(argv)
    if a.check_args:print(__import__('json').dumps(common.printable(a)));return 0
    value=ensure(a)
    print(__import__('json').dumps(dict(status='INPUTS_READY',manifest=str(a.manifest),rows=len(value['records']),manifest_sha256=value['manifest_sha256'])))
    return 0


if __name__=='__main__':raise SystemExit(main())
