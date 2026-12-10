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
                dict(Counter(r['category'] for r in rows))!=config.MMAR_GROUPS):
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
    else:
        from mizar_s1_ced_reasonaqa5000_eval import sample, dataset as reason
        from mizar_layer_pair_search.data import reasonaqa_mcq
        manifest=sample.load_manifest(a.source_manifest,a.test_json)
        rows=manifest['records'];refs={}
        if a.audio_manifest.is_file():
            from mizar_s1_ced_reasonaqa5000_eval.storage import object_sha
            cached=read(a.audio_manifest)
            if cached.get('manifest_sha256')!=object_sha({k:v for k,v in cached.items() if k!='manifest_sha256'}):
                raise ValueError('audio source manifest seal differs')
            if (len(cached['records'])!=5000 or [r['id'] for r in cached['records']]!=[r['id'] for r in rows]
                    or any(c['original_record']!=r['original_record'] for c,r in zip(cached['records'],rows))):
                raise ValueError('audio references must come from exactly the original fixed5000')
            refs={r['id']:r['audio_ref'] for r in cached['records']}
            files[str(a.audio_manifest)]=common.file_sha(a.audio_manifest)
        resolver=reason.AudioResolver(a);records=[];excluded=[]
        for index,row in enumerate(rows):
            if row['category']=='clotho_aqa_yesno':
                excluded.append(dict(id=row['id'],source_index=index,reason='user_excluded_yesno'));continue
            if row['category'] not in ('audiocaps_mcq','clotho_mcq'):raise ValueError('unknown fixed5000 category')
            original=row['original_record']
            if original['filepath2'].strip() and original['filepath2'].strip()!=original['filepath1'].strip():
                raise ValueError('two distinct recordings cannot be silently ignored: '+row['id'])
            question,choices=reasonaqa_mcq(original)
            try:
                answer=original.get('answer')
                match=re.match(r'^\s*([a-dA-D])[).]\s*',answer) if isinstance(answer,str) else None
                if match is None:raise ValueError('explicit MCQ GT label required')
                target=gold.slot(answer,choices)
            except ValueError as exc:
                excluded.append(dict(id=row['id'],source_index=index,reason='gt_not_unique_valid_option',
                                     error=str(exc),question=question,answer=answer,choices=choices,
                                     original_record=original));continue
            if refs:
                ref=refs[row['id']]
                if ref.get('kind')!='file':raise ValueError('ReasonAQA MCQ requires original encoded file')
                path=Path(ref['path'])
            else:path=Path(resolver.resolve(original['filepath1'],row['category'])['path'])
            records.append(dict(index=len(records),source_index=index,source_row_index=row['source_row_index'],
                                id=row['id'],group=row['category'],question=question,choices=choices,
                                gold_index=target,original_record=original,audio={'path':paths.canonical(path)}))
        if len(records)+len(excluded)!=5000 or not records:raise ValueError('fixed5000 MCQ partition differs')
        audit=dict(source_rows=5000,source_ids=[r['id'] for r in rows],included=len(records),excluded=excluded,
                   source_manifest_sha256=manifest['manifest_sha256'],groups=dict(Counter(r['group'] for r in records)))
        files.update({str(p):common.file_sha(p) for p in (a.source_manifest,a.test_json)})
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
        if record['readout']+1>8192:raise ValueError('native context exceeded; truncation prohibited')
        record['record_sha256']=common.sha(record)
        if number%250==0 or number==len(records):
            print(json.dumps(dict(event='KNOCKOUT_INPUTS',stage='token_spans',completed=number,rows=len(records))),flush=True)
    body=dict(schema='knockout_inputs_v4',task=a.task,protocol=config.protocol(a.window_width),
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
    if value['manifest_sha256']!=common.sha({k:v for k,v in value.items() if k!='manifest_sha256'}):
        raise ValueError('input manifest seal differs')
    records=value['records']
    if [r['index'] for r in records]!=list(range(len(records))) or len({r['id'] for r in records})!=len(records):
        raise ValueError('input inventory/order differs')
    for r in records:
        if r['record_sha256']!=common.sha({k:v for k,v in r.items() if k!='record_sha256'}):
            raise ValueError('input record seal differs')
    return value


def verify_sources(value):
    verify(value)
    for name,sha in value['sources'].items():
        if common.file_sha(name)!=sha:raise ValueError('source changed: '+name)
