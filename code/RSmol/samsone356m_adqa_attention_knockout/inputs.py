"""ADQA metadata-only cohort and relative audio identity; no audio content hashes."""
import json
from collections import Counter
from pathlib import Path,PurePosixPath
from samsone_stage1 import common
from samsone356m_adqa_eval.data import normalized,choice_values,audio_path
from . import config,spans

# Reuse only the immutable manifest/journal diagnostics, never the old input reader.
from samsone356m_attention_knockout.inputs import read,verify,verify_sources,freeze,InputMismatch


def raw_records(a):
    before=common.file_sha(a.metadata_json)
    rows=[json.loads(line) for line in a.metadata_json.read_text(encoding='utf-8-sig').splitlines()]
    if len(rows)!=3000:raise ValueError(f'complete ADQA source requires3000 rows; found{len(rows)}')
    records=[];excluded=[];ids=set();duplicates=[];empties=[];multigold=[]
    for index,row in enumerate(rows):
        if not isinstance(row,dict):raise ValueError(f'ADQA row{index} must be object')
        for key in ('id','audio_path','question_text'):
            if not isinstance(row.get(key),str) or not row[key].strip():raise ValueError(f'ADQA row{index} invalid {key}')
        if row['id'] in ids:raise ValueError('duplicate ADQA ID: '+row['id'])
        ids.add(row['id']);json.dumps(row,allow_nan=False)
        values=choice_values(row.get('multi_choice'))
        raw=row['audio_path'];relative=PurePosixPath(raw)
        if relative.is_absolute() or '..' in relative.parts or '\\' in raw or ':' in raw or str(relative)!=raw:
            raise ValueError('ADQA unsafe/noncanonical relative path: '+raw)
        answer=row.get('answer')
        if not isinstance(answer,str):raise ValueError('ADQA answer must be string: '+row['id'])
        gold=[i for i,c in enumerate(values) if c and c==normalized(answer)]
        if not gold:
            excluded.append(dict(source_index=index,id=row['id'],reason='unmatched_gt',original_record=row));continue
        # Existence/nonempty/containment only. Do not call prepare/iterate/_sample.
        audio_path(a,row)
        duplicate=len([v for v in values if v])!=len({v for v in values if v})
        if duplicate:duplicates.append(row['id'])
        if any(not v for v in values):empties.append(row['id'])
        if len(gold)>1:multigold.append(dict(id=row['id'],gold_slots=gold))
        groups=[f'original_slots_{len(values)}',f'valid_slots_{sum(bool(v) for v in values)}',
                'duplicate_options' if duplicate else 'unique_options','multi_gold' if len(gold)>1 else 'single_gold']
        records.append(dict(index=len(records),source_index=index,id=row['id'],question=row['question_text'],
            choices=row['multi_choice'],gold_slots=gold,original_record=row,groups=groups,
            audio={'path':raw,'scope':'ADQA_dataset_relative'}))
    if not records:raise ValueError('ADQA cohort empty after GT audit')
    if before!=common.file_sha(a.metadata_json):raise ValueError('ADQA metadata changed during read')
    audit=dict(source_rows=3000,included=len(records),excluded=excluded,source_ids=[r['id'] for r in rows],
        metadata_sha256=before,original_slot_counts=dict(Counter(str(len(r['multi_choice'])) for r in rows)),
        duplicate_option_ids=duplicates,empty_option_ids=empties,multiple_gold=multigold,
        unique_audio_paths=len({r['audio']['path'] for r in records}),
        audio_decoded=False,audio_hash_verification='disabled_user_requested')
    return records,audit,{str(a.metadata_json):before}


def materialize(a,record):
    """Resolve a single question at inference time; never persist mount-specific paths."""
    path=audio_path(a,dict(id=record['id'],audio_path=record['audio']['path']))
    return dict(record,audio={'path':str(path)})


def ensure(a):
    common.offline();common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone356m_eval.model import validate_assets
    asset=validate_assets(a)
    tokenizer=AutoTokenizer.from_pretrained(a.text_model_dir,local_files_only=True)
    mapping={int(v):int(k) for k,v in read(common.PACKAGE/'prune_map.json').items()}
    records,audit,files=raw_records(a)
    for number,record in enumerate(records,1):
        try:
            record.update(spans.build(record['question'],record['choices'],tokenizer,mapping,Samsone356M._normalise_prompt))
            config.edges(record,'question_to_options')
        except Exception as exc:raise ValueError(f'ADQA token/span id={record["id"]}: {exc}') from exc
        if any(not record['choice_valid_mask'][i] for i in record['gold_slots']):raise ValueError('empty gold slot')
        if record['readout']+1>8192:raise ValueError('context exceeded; no truncation allowed')
        record['record_sha256']=common.sha(record)
        if number%250==0 or number==len(records):
            print(json.dumps(dict(event='ADQA_KNOCKOUT_INPUTS',stage='token_spans',completed=number,rows=len(records),audio_hash_verification='disabled')),flush=True)
    body=dict(schema='adqa_knockout_inputs_v1',task='adqa',protocol=config.protocol(a.window_width),
        tokenizer=asset['tokenizer'],tokenizer_backend_sha256=asset['tokenizer_backend_sha256'],sources=files,audit=audit,records=records)
    value=json.loads(json.dumps(dict(body,manifest_sha256=common.sha(body)),allow_nan=False))
    return freeze(a,value)
