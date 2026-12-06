"""Freeze exact original cohorts, MCQ exclusion audit, native tokens and audio SHA."""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from samsone_stage1 import common, dataset
from samsone_eval.storage import output_lock, claim_output
from . import config, spans


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def norm(value):return unicodedata.normalize('NFKC',value).strip().casefold()


def gold_slot(answer,choices):
    if not isinstance(answer,str):raise ValueError('GT must be text')
    # First use exact option bodies. Do not confuse a body that itself is a letter with a label.
    matches=[i for i,c in enumerate(choices) if c.strip() and norm(c)==norm(answer)]
    if len(matches)==1:return matches[0]
    if matches:raise ValueError('ambiguous duplicate GT bodies')
    match=re.fullmatch(r'\s*(?:\(([a-zA-Z])\)|([a-zA-Z])(?:[).])?)(?:\s+(.+))?\s*',answer)
    if match:
        i=ord((match[1] or match[2]).lower())-97
        if 0<=i<len(choices) and choices[i].strip() and (match[3] is None or norm(match[3])==norm(choices[i])):
            return i
    raise ValueError('GT does not uniquely identify a valid original option')


def raw_records(a):
    _,mmar=dataset.helpers()
    files={}
    if a.task=='mmar':
        rows=mmar.load_mmar_records(a.metadata_json)
        audit=mmar.audit_mmar_artifacts(a.metadata_json,a.audio_root,a.evaluation_script,rows)
        if audit['status']!='PASS' or len(rows)!=1000 or dict(Counter(r['category'] for r in rows))!=config.MMAR_GROUPS:
            raise ValueError('complete official MMAR1000 category/artifact audit required')
        records=[]
        for index,row in enumerate(rows):
            try:gold=gold_slot(row['answer'],row['choices'])
            except ValueError as exc:raise ValueError(f'MMAR GT audit failed id={row["id"]}: {exc}') from exc
            path=mmar.resolve_mmar_audio_path(a.audio_root,row['audio_path'])
            records.append(dict(index=index,source_index=index,id=str(row['id']),group=row['category'],
                                question=row['question'],choices=row['choices'],gold_index=gold,
                                original_record=row,audio={'path':str(path)}))
        files={str(p):common.file_sha(p) for p in (a.metadata_json,a.evaluation_script)}
        audit=dict(official=audit,included=len(records),excluded=[])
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
            match=re.match(r'^\s*([a-dA-D])[).]\s*',original['answer'])
            if match is None:raise ValueError('explicit MCQ GT label required: '+row['id'])
            if refs:
                ref=refs[row['id']]
                if ref.get('kind')!='file':raise ValueError('ReasonAQA MCQ requires original encoded file')
                path=Path(ref['path'])
            else:path=Path(resolver.resolve(original['filepath1'],row['category'])['path'])
            records.append(dict(index=len(records),source_index=index,source_row_index=row['source_row_index'],
                                id=row['id'],group=row['category'],question=question,choices=choices,
                                gold_index=ord(match[1].lower())-97,original_record=original,audio={'path':str(path)}))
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
    for record in records:
        try:record.update(spans.build(record['question'],record['choices'],tokenizer,mapping,Samsone356M._normalise_prompt))
        except Exception as exc:raise ValueError(f'token/span audit id={record["id"]}: {exc}') from exc
        if not record['choice_valid_mask'][record['gold_index']]:raise ValueError('gold is empty')
        if record['readout']+1>8192:raise ValueError('native context exceeded; truncation prohibited')
        path=Path(record['audio']['path'])
        if not path.is_file() or not path.stat().st_size:raise FileNotFoundError(path)
        record['audio_source_sha256']=common.file_sha(path)
        record['record_sha256']=common.sha(record)
    body=dict(schema='knockout_inputs_v1',task=a.task,protocol=config.protocol(a.window_width),
              tokenizer=asset['tokenizer'],tokenizer_backend_sha256=asset['tokenizer_backend_sha256'],
              sources=files,audit=audit,records=records)
    value=json.loads(json.dumps(dict(body,manifest_sha256=common.sha(body)),allow_nan=False))
    with output_lock(a.manifest.parent):
        claim_output(a.manifest.parent,dict(task=a.task,manifest_sha256=value['manifest_sha256']))
        if a.manifest.exists() and read(a.manifest)!=value:raise ValueError('frozen inputs changed; use new manifest/output')
        common.write_json(a.manifest,value)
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


def verify_sources(value, audio=False):
    verify(value)
    for name,sha in value['sources'].items():
        if common.file_sha(name)!=sha:raise ValueError('source changed: '+name)
    if audio:
        for r in value['records']:
            if common.file_sha(r['audio']['path'])!=r['audio_source_sha256']:raise ValueError('audio changed: '+r['id'])
