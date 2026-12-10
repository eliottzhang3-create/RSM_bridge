"""Freeze original cohorts, MCQ exclusions, native tokens and audio paths; no audio hashes."""
import json
import re
import time
from collections import Counter
from pathlib import Path
from samsone_stage1 import common, dataset
from samsone_eval.storage import output_lock, claim_output
from . import config, spans, gold, paths


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


gold_slot=gold.slot


def source_artifacts_usable(audit,rows,excluded):
    if audit['status']=='PASS':return True
    # Keep the original FAIL audit, but allow scorer-schema faults confined to
    # excluded GT/options rows. ID/scorer/category/audio failures still block.
    if (not audit.get('failures') or audit.get('audio_files_resolved')!=len(rows) or
            any(not error.startswith('invalid records: ') for error in audit['failures'])):
        return False
    incompatible={i for i,r in enumerate(rows) if (
        not str(r.get('id','')).strip() or not str(r.get('question','')).strip() or
        not isinstance(r.get('choices'),list) or not 2<=len(r['choices'])<=6 or
        any(not isinstance(c,str) for c in r['choices']) or
        not isinstance(r.get('answer'),str) or not r['answer'].strip())}
    return bool(incompatible) and incompatible<={r['source_index'] for r in excluded}


def raw_records(a):
    _,mmar=dataset.helpers()
    files={}
    if a.task=='mmar':
        rows=mmar.load_mmar_records(a.metadata_json)
        retained,gold_audit=gold.audit_rows(rows)
        audit=mmar.audit_mmar_artifacts(a.metadata_json,a.audio_root,a.evaluation_script,rows)
        if (not source_artifacts_usable(audit,rows,gold_audit['excluded']) or len(rows)!=1000 or
                dict(Counter(r['category'] for r in rows))!=config.SOURCE_GROUPS):
            raise ValueError('complete official MMAR1000 category/artifact audit required')
        records=[]
        for index,row,target in retained:
            path=mmar.resolve_mmar_audio_path(a.audio_root,row['audio_path'])
            record=dict(index=len(records),source_index=index,id=str(row['id']),group=row['category'],
                        question=row['question'],choices=row['choices'],gold_index=target,
                        original_record=row,audio={'path':paths.canonical(path)})
            records.append(record)
        files={str(p):common.file_sha(p) for p in (a.metadata_json,a.evaluation_script)}
        audit=dict(official=audit,source_rows=len(rows),included=len(records),excluded=gold_audit['excluded'],gold_mapping=gold_audit,
                   artifact_eligibility='PASS',
                   groups=dict(Counter(r['group'] for r in records)))
    if len({r['id'] for r in records})!=len(records):raise ValueError('duplicate source IDs')
    return records,audit,files


def ensure(a):
    common.offline();common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone356m_eval.model import validate_assets
    asset=validate_assets(a)
    tokenizer=AutoTokenizer.from_pretrained(a.text_model_dir,local_files_only=True)
    mapping={int(v):int(k) for k,v in read(common.PACKAGE/'prune_map.json').items()}
    records,audit,files=raw_records(a)
    print(json.dumps(dict(event='KNOCKOUT_INPUTS',stage='token_spans',task=a.task,rows=len(records),audio_hash_verification='disabled')),flush=True)
    reference=read(config.PACKAGE/'reference_cohort.json')
    if (audit['official']['metadata_sha256']!=reference['metadata_sha256'] or audit['official']['evaluation_sha256']!=reference['evaluation_sha256']
            or [r['id'] for r in records]!=reference['ids'] or [r['group'] for r in records]!=reference['groups']
            or [{'id':r['id'],'source_index':r['source_index']} for r in audit['excluded']]!=reference['excluded']):
        raise ValueError('MMAR cohort differs from prior Full995 IDs/order/categories/exclusions')
    for number,record in enumerate(records,1):
        try:record.update(spans.build(record['question'],record['choices'],tokenizer,mapping,Samsone356M._normalise_prompt))
        except Exception as exc:raise ValueError(f'token/span audit id={record["id"]}: {exc}') from exc
        if not record['choice_valid_mask'][record['gold_index']]:raise ValueError('gold is empty')
        if record['readout']+1>1000:raise ValueError('original training forward width1000 exceeded; no truncation')
        record['answer_prefix_length']=record['readout']
        if record['prompt_normalized'][-1]!=' ' or tokenizer.decode([record['prompt_original_ids'][-1]],clean_up_tokenization_spaces=False)!=' ':raise ValueError('native post-colon predictor space differs')
        record['record_sha256']=common.sha(record)
        if number%250==0 or number==len(records):
            print(json.dumps(dict(event='KNOCKOUT_INPUTS',stage='token_spans',completed=number,rows=len(records))),flush=True)
    body=dict(schema=config.SCHEMA,task=a.task,protocol=config.protocol(a.window_width,a.path),
              tokenizer=asset['tokenizer'],tokenizer_backend_sha256=asset['tokenizer_backend_sha256'],
              sources=files,audit=audit,records=records)
    value=json.loads(json.dumps(dict(body,manifest_sha256=common.sha(body)),allow_nan=False))
    return freeze(a,value)


class InputMismatch(ValueError):
    def __init__(self,report):
        self.input_mismatch=report
        names=', '.join(d['path'] for d in report['differences'][:8])
        super().__init__('attention knockout frozen input identity differs at '+names+
                         '; diagnostics: '+report['diagnostics_path'])


def mismatch(a,expected,actual,value,kind):
    from samsone356m_layer_reversion.admission import identity_differences
    differences=identity_differences(expected,actual)
    directory=a.manifest.parent.parent/(a.manifest.parent.name+f'.input-mismatch-{time.time_ns()}')
    report=dict(kind=kind,task=a.task,manifest_path=str(a.manifest),
                difference_count=len(differences),differences=differences[:64],
                expected_manifest_sha256=expected.get('manifest_sha256'),actual_manifest_sha256=value['manifest_sha256'],
                diagnostics_path=str(directory/'diagnostics.json'),actual_manifest_path=str(directory/'actual_manifest.json'))
    common.write_json(directory/'actual_manifest.json',value)
    common.write_json(directory/'diagnostics.json',report)
    return InputMismatch(report)


def freeze(a,value):
    # Compare full saved content BEFORE its small ownership hash, so failures
    # identify fields. Never overwrite an existing manifest or owner on failure.
    verify(value)
    owner=dict(task=a.task,manifest_sha256=value['manifest_sha256'])
    with output_lock(a.manifest.parent):
        if a.manifest.exists():
            saved=verify(read(a.manifest))
            if saved!=value:raise mismatch(a,saved,value,value,'manifest_content')
        config_path=a.manifest.parent/'run_config.json'
        if config_path.exists() and read(config_path)!=owner:
            raise mismatch(a,read(config_path),owner,value,'manifest_owner')
        claim_output(a.manifest.parent,owner)
        if not a.manifest.exists():common.write_json(a.manifest,value)
    return value


def verify(value):
    p=value.get('protocol',{})
    if (value.get('schema')!=config.SCHEMA or p!=config.protocol(p.get('width'),p.get('path'))):
        raise ValueError('wrong grouped hybrid input schema/protocol')
    if value['manifest_sha256']!=common.sha({k:v for k,v in value.items() if k!='manifest_sha256'}):
        raise ValueError('input manifest seal differs')
    records=value['records']
    if [r['index'] for r in records]!=list(range(len(records))) or len({r['id'] for r in records})!=len(records):
        raise ValueError('input inventory/order differs')
    for r in records:
        if r['record_sha256']!=common.sha({k:v for k,v in r.items() if k!='record_sha256'}):
            raise ValueError('input record seal differs')
        if (r.get('answer_prefix_length')!=r['readout'] or not 52<r['readout']<1000
                or not r['option_union'] or any(not 52<=q<r['readout'] for q in r['option_union'])):
            raise ValueError('native space boundary or option query positions differ')
    return value


def verify_sources(value):
    verify(value)
    for name,sha in value['sources'].items():
        if common.file_sha(name)!=sha:raise ValueError('source changed: '+name)
