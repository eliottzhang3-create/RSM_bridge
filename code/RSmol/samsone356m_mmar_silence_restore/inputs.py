"""Same original995 MMAR cohort and native BPE, with no audio content scans."""
import json
from pathlib import Path
from samsone_stage1 import common
from samsone_eval.storage import output_lock,claim_output
from samsone356m_loop_mmar_attention_knockout.inputs import raw_records
from . import config,spans


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def ensure(a):
    common.offline();common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone356m_eval.model import validate_assets
    asset=validate_assets(a);tokenizer=AutoTokenizer.from_pretrained(a.text_model_dir,local_files_only=True)
    mapping={int(v):int(k) for k,v in read(common.PACKAGE/'prune_map.json').items()}
    records,audit,files=raw_records(a);reference=read(config.PACKAGE/'reference_cohort.json')
    if (len(records)!=config.ROWS or audit['official']['metadata_sha256']!=reference['metadata_sha256']
            or audit['official']['evaluation_sha256']!=reference['evaluation_sha256']
            or [r['id'] for r in records]!=reference['ids'] or [r['group'] for r in records]!=reference['groups']
            or [{'id':r['id'],'source_index':r['source_index']} for r in audit['excluded']]!=reference['excluded']):
        raise ValueError('MMAR cohort differs from previous995 original IDs/order/categories/exclusions')
    for r in records:
        r.update(spans.build(r['question'],r['choices'],tokenizer,mapping,Samsone356M._normalise_prompt))
        r['row_index']=r['index'];r['gold_slots']=[r['gold_index']]
        if not r['choice_valid_mask'][r['gold_index']] or r['readout']+1>8192:raise ValueError('invalid gold/context')
        r['record_sha256']=common.sha(r)
    body=dict(schema='mmar_silence_restore_inputs_v1',protocol=config.protocol(),sources=files,audit=audit,records=records,
        tokenizer=asset['tokenizer'],tokenizer_backend_sha256=asset['tokenizer_backend_sha256'],audio_root=str(a.audio_root))
    value=json.loads(json.dumps(dict(body,manifest_sha256=common.sha(body)),allow_nan=False));verify(value)
    owner=dict(task='mmar',manifest_sha256=value['manifest_sha256'])
    with output_lock(a.manifest.parent):
        if a.manifest.exists() and read(a.manifest)!=value:raise ValueError('existing manifest differs; use a new namespace')
        claim_output(a.manifest.parent,owner)
        if not a.manifest.exists():common.write_json(a.manifest,value)
    return value


def verify(value):
    if (value.get('schema')!='mmar_silence_restore_inputs_v1' or value['manifest_sha256']!=common.sha({k:v for k,v in value.items() if k!='manifest_sha256'})
            or value['protocol']!=config.protocol()):raise ValueError('input manifest identity differs')
    records=value['records']
    if len(records)!=config.ROWS or [r['index'] for r in records]!=list(range(len(records))) or len({r['id'] for r in records})!=len(records):raise ValueError('MMAR coverage/order differs')
    for r in records:
        if r['record_sha256']!=common.sha({k:v for k,v in r.items() if k!='record_sha256'}) or r['gold_slots']!=[r['gold_index']] or r['row_index']!=r['index']:raise ValueError('record identity differs')
        if not r['option_union'] or len(set(r['option_union']))!=len(r['option_union']) or any(not 52<=i<r['readout'] for i in r['option_union']):raise ValueError('invalid Options positions')
    return value


def describe(instance,records):
    for r in records:
        if instance._tokenize(r['prompt_normalized'])['input_ids'][0].cpu().tolist()!=r['prompt_ids'] or r['readout']+1>instance.model.text_model.model.config.max_position_embeddings:
            raise ValueError('actual model tokenizer/context differs: '+r['id'])
    return records


def verify_sources(value):
    verify(value)
    for path,sha in value['sources'].items():
        if common.file_sha(path)!=sha:raise ValueError('source changed: '+path)
    root=Path(value['audio_root']).resolve()
    for r in value['records']:
        path=Path(r['audio']['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size<=0:raise ValueError('audio missing/empty/outside root: '+r['id'])
