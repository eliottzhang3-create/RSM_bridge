"""Original MMAR metadata, same GT eligibility, fresh Eureka token/span seal."""
import json
import copy
import time
from collections import Counter
from pathlib import Path
from eureka_audio import common
from samsone_stage1 import dataset
from samsone_eval.storage import output_lock,claim_output
from . import config,spans,gold,paths


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def source_artifacts_usable(audit,rows,excluded):
    if audit['status']=='PASS': return True
    if (not audit.get('failures') or audit.get('audio_files_resolved')!=len(rows)
            or any(not error.startswith('invalid records: ') for error in audit['failures'])): return False
    incompatible={i for i,r in enumerate(rows) if (
        not str(r.get('id','')).strip() or not str(r.get('question','')).strip()
        or not isinstance(r.get('choices'),list) or not 2<=len(r['choices'])<=6
        or any(not isinstance(c,str) for c in r['choices'])
        or not isinstance(r.get('answer'),str) or not r['answer'].strip())}
    return bool(incompatible) and incompatible<={r['source_index'] for r in excluded}


def raw_records(a):
    _,mmar=dataset.helpers();rows=mmar.load_mmar_records(a.metadata_json)
    retained,gold_audit=gold.audit_rows(rows)
    official=mmar.audit_mmar_artifacts(a.metadata_json,a.audio_root,a.evaluation_script,rows)
    if (len(rows)!=1000 or dict(Counter(r['category'] for r in rows))!=config.MMAR_GROUPS
            or not source_artifacts_usable(official,rows,gold_audit['excluded'])):
        raise ValueError('complete official MMAR1000 artifact/category audit required')
    records=[]
    for index,row,target in retained:
        path=mmar.resolve_mmar_audio_path(a.audio_root,row['audio_path'])
        records.append(dict(index=len(records),source_index=index,id=str(row['id']),group=row['category'],
            question=row['question'],choices=row['choices'],gold_index=target,original_record=row,
            audio=dict(path=paths.canonical(path))))
    if len({r['id'] for r in records})!=len(records): raise ValueError('duplicate source ID')
    audit=dict(official=official,source_rows=len(rows),included=len(records),excluded=gold_audit['excluded'],
        gold_mapping=gold_audit,groups=dict(Counter(r['group'] for r in records)),audio_content_hashes=False)
    return records,audit,{str(p):common.file_sha(p) for p in (a.metadata_json,a.evaluation_script)}


def verify(value):
    if (value.get('schema')!=config.SCHEMA or value.get('task')!='mmar' or value.get('protocol')!=config.protocol()
            or value.get('manifest_sha256')!=common.sha({k:v for k,v in value.items() if k!='manifest_sha256'})):
        raise ValueError('input schema/protocol/seal differs')
    records=value['records']
    if (not records or [r['index'] for r in records]!=list(range(len(records)))
            or len({r['id'] for r in records})!=len(records)): raise ValueError('input inventory differs')
    for r in records:
        if r['record_sha256']!=common.sha({k:v for k,v in r.items() if k!='record_sha256'}):
            raise ValueError('record seal differs')
        expanded=spans.expand(r,1)
        if r['candidate_token_ids'][r['gold_index']] is None or expanded['readout']<=max(expanded['option_union']):
            raise ValueError('invalid candidate/span inventory')
    return value


class InputMismatch(ValueError):
    def __init__(self,report):
        self.input_mismatch=report
        super().__init__('frozen inputs differ; inspect '+report['diagnostics_path'])


def ensure(a):
    from eureka_audio import assets
    processor=assets.processor_check(a.model_dir)
    records,audit,sources=raw_records(a)
    records=copy.deepcopy(records)
    for number,record in enumerate(records,1):
        record.update(spans.build(record['question'],record['choices'],processor))
        record['record_sha256']=common.sha(record)
        if number%250==0 or number==len(records):
            print(json.dumps(dict(event='EUREKA_KO_INPUTS',completed=number,rows=len(records))),flush=True)
    body=dict(schema=config.SCHEMA,task='mmar',protocol=config.protocol(),sources=sources,audit=audit,records=records,
        tokenizer_files={n:common.file_sha(a.model_dir/n) for n in ('tokenizer.json','tokenizer_config.json','chat_template.json')})
    value=json.loads(json.dumps(dict(body,manifest_sha256=common.sha(body)),allow_nan=False));verify(value)
    owner=dict(task='mmar',manifest_sha256=value['manifest_sha256'])
    with output_lock(a.manifest.parent):
        saved=verify(read(a.manifest)) if a.manifest.exists() else None
        owner_path=a.manifest.parent/'run_config.json'
        if (saved is not None and saved!=value) or (owner_path.exists() and read(owner_path)!=owner):
            directory=a.manifest.parent.parent/(a.manifest.parent.name+f'.input-mismatch-{time.time_ns()}')
            from .admission import identity_differences
            report=dict(diagnostics_path=str(directory/'diagnostics.json'),
                differences=identity_differences(saved or read(owner_path),value if saved is not None else owner))
            common.write_json(directory/'actual_manifest.json',value);common.write_json(directory/'diagnostics.json',report)
            raise InputMismatch(report)
        claim_output(a.manifest.parent,owner)
        if saved is None: common.write_json(a.manifest,value)
    return value


def verify_sources(value):
    verify(value)
    for path,sha in value['sources'].items():
        if common.file_sha(path)!=sha: raise ValueError('metadata/scorer changed: '+path)
