"""Complete ADQA metadata, native-only token spans; audio is never content hashed."""
import json
from pathlib import Path
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis import data
from . import config,spans


def read(path):
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError('duplicate JSON key: '+k)
            out[k]=v
        return out
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=unique,
                      parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON: '+x)))


def describe(instance,rows):
    result=[]
    for row in rows:
        d=spans.build(row['question'],row['choices'],instance.model.text_model.tokenizer,
                      instance._original_to_pruned_token_id,instance._normalise_prompt)
        if (d['prompt']!=row['prompt'] or instance._tokenize(d['prompt_normalized'])['input_ids'][0].cpu().tolist()!=d['prompt_ids']
                or d['readout']+1>instance.model.text_model.model.config.max_position_embeddings):
            raise ValueError('native prompt/context differs: '+row['id'])
        r=dict(row,**d)
        r['regions']=dict(audio=list(range(1,51)),options=d['option_union'],readout=[d['readout']])
        validate(r);r['record_sha256']=common.sha(r);result.append(r)
    return result


def validate(r):
    regions=r['regions'];length=r['readout']+1
    if (set(regions)!=set(config.REGIONS) or regions['audio']!=list(range(1,51))
            or regions['options']!=r['option_union'] or regions['readout']!=[length-1]
            or length!=52+len(r['prompt_ids']) or not r['gold_slots']
            or any(r['candidate_token_ids'][i] is None for i in r['gold_slots'])):
        raise ValueError('invalid region/label/gold/readout contract')
    all_indices=[]
    for name,values in regions.items():
        if not values or len(set(values))!=len(values) or any(type(i) is not int or not 0<=i<length for i in values):
            raise ValueError('invalid patch indices: '+name)
        all_indices.extend(values)
    if len(set(all_indices))!=len(all_indices) or any(not 52<=i<r['readout'] for i in regions['options']):
        raise ValueError('patch regions overlap or option bounds differ')


def manifest(a,rows,audit):
    value=dict(schema='adqa_native_real_coda_logits_inputs_v1',records=rows,audit=audit,
        metadata_path=str(a.metadata_json),audio_root=str(a.audio_root),
        audio_identity='relative_path_no_content_hash',protocol=config.protocol())
    value['manifest_sha256']=common.sha(value)
    return value


def verify(value):
    if value.get('manifest_sha256')!=common.sha({k:v for k,v in value.items() if k!='manifest_sha256'}):
        raise ValueError('manifest checksum differs')
    rows=value['records']
    if len(rows)!=config.ROWS or value.get('protocol')!=config.protocol():raise ValueError('incomplete/wrong input protocol')
    for i,r in enumerate(rows):
        validate(r)
        if r['row_index']!=i or r['record_sha256']!=common.sha({k:v for k,v in r.items() if k!='record_sha256'}):
            raise ValueError('input record identity differs')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate input IDs')
    return value


def verify_sources(value):
    verify(value)
    if common.file_sha(value['metadata_path'])!=value['audit']['assets']['metadata_sha256']:
        raise ValueError('metadata changed')
    root=Path(value['audio_root']).resolve()
    for r in value['records']:
        path=(root/r['audio_relative']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size<=0:
            raise ValueError('audio missing/empty/outside root: '+r['id'])


def ensure(a,value):
    verify(value)
    from samsone_eval.storage import output_lock
    with output_lock(a.manifest.parent):
        if a.manifest.exists():
            if read(a.manifest)!=value:raise ValueError('existing manifest identity differs; use a new output/manifest namespace')
        else:common.write_json(a.manifest,value)
    return value
