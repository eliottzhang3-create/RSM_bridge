"""Read-only validation of complete prior raw generations; never trust PASS alone."""
import hashlib
import json
from samsone_stage1 import common
from samsone_eval.storage import validate_generation
from . import config


def serialized_config(value):
    """Compare the saved JSON representation, preserving every semantic field.

    PretrainedConfig.to_dict() contains integer id2label/pruned_heads keys,
    whereas run_config.json necessarily has string object keys. Tuples also
    round-trip as lists. Reject colliding JSON keys instead of masking them.
    Only the two already-registered home aliases in path metadata are unified.
    """
    def unique_object(pairs):
        result={}
        for key,item in pairs:
            if key in result:raise ValueError('duplicate serialized config key: '+key)
            result[key]=item
        return result
    result=json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False),object_pairs_hook=unique_object)
    def paths(item):
        if isinstance(item,dict):
            return {key:config.canonical(v) if key in ('_name_or_path','name_or_path') and isinstance(v,str)
                    else paths(v) for key,v in item.items()}
        if isinstance(item,list):return [paths(v) for v in item]
        return item
    return paths(result)


def config_differences(source,current,path=''):
    """Leaf-level diagnostics; no fields are dropped from config comparison."""
    if source==current:return []
    if isinstance(source,dict) and isinstance(current,dict):
        result=[]
        for key in sorted(set(source)|set(current)):
            name=path+'.'+key if path else key
            if key not in source or key not in current:
                result.append(dict(field=name,source_present=key in source,current_present=key in current,
                    source=source.get(key),current=current.get(key)))
            else:result.extend(config_differences(source[key],current[key],name))
        return result
    if isinstance(source,list) and isinstance(current,list) and len(source)==len(current):
        return [r for i,(a,b) in enumerate(zip(source,current)) for r in config_differences(a,b,path+f'[{i}]')]
    return [dict(field=path,source=source,current=current)]


def compare_configs(binding,model):
    report={}
    for key in ('text_config','whisper_config','feature_extractor_config'):
        source,current=serialized_config(binding.get(key)),serialized_config(model.get(key))
        differences=config_differences(source,current,key)
        if differences:
            raise ValueError('native source model/frontend assets differ: '+key+'; '+json.dumps(
                dict(difference_count=len(differences),differences=differences[:32]),ensure_ascii=False,allow_nan=False))
        report[key]=dict(equal_after_serialization=True,raw_equal=binding.get(key)==model.get(key),
            policy='JSON_roundtrip_unique_keys_and_registered_home_path_metadata_aliases')
    return report


def load(a,model,audit,catalog,descriptions):
    directory=a.native_source_dir
    if directory is None or not directory.exists():
        return {},dict(status='GENERATE_FRESH',reason='no complete native source directory')
    rawpath=directory/'raw_generations.jsonl'
    if not rawpath.exists() or not (directory/'run_config.json').exists():
        return {},dict(status='GENERATE_FRESH',reason='source has no complete raw/config',directory=str(directory))
    raw=rawpath.read_bytes()
    if not raw.endswith(b'\n'):
        return {},dict(status='GENERATE_FRESH',reason='source raw has unfinished tail',directory=str(directory))
    rows=[json.loads(v) for v in raw.splitlines()]
    if len(rows)!=len(catalog):
        return {},dict(status='GENERATE_FRESH',reason='source generation cohort incomplete',rows=len(rows),directory=str(directory))
    binding=json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    if (binding.get('checkpoint_sha256')!=model['checkpoint_sha256'] or binding.get('benchmark')!=a.dataset
            or binding.get('metadata_sha256')!=audit['assets']['metadata_sha256']
            or binding.get('model')!=config.MODELS[a.model]['key'] or binding.get('tokenizer')!=model['tokenizer']):
        raise ValueError('native source checkpoint/data/tokenizer identity differs; preserve source and use --no-native-reuse to regenerate')
    config_comparison=compare_configs(binding,model)
    reference=common.protocol()
    for key in ('dtype','sample_rate','audio_backend','audio_samples','crop','audio_tokens','sep','prompt','prompt_eos_appended',
                'fixed_prompt_length','generation','do_sample','num_beams','use_cache','max_new_tokens','decode_skip_special_tokens','public_api_strip'):
        if binding.get('protocol',{}).get(key)!=reference[key]:
            raise ValueError('native source generation/frontend protocol differs: '+key)
    saved={}
    for sample,d,row in zip(catalog,descriptions,rows):
        previous=row.get('sample',{});generation=row['generation']
        if (row.get('row_index')!=sample['row_index'] or previous.get('id')!=sample['id']
                or row.get('record_sha256')!=common.sha({k:v for k,v in row.items() if k!='record_sha256'})
                or any(previous.get(k)!=sample[k] for k in ('question','choices','answer','prompt','official_record'))
                or generation.get('prompt_token_ids')!=d['native']['token_ids']
                or generation.get('prompt_normalized')!=d['native']['normalized']):
            raise ValueError('native source raw/sample/prompt identity differs: '+sample['id'])
        path=previous.get('audio_path')
        expected=str(a.audio_root/sample['audio_relative'])
        if path not in (sample['audio_relative'],sample['official_record'].get('audio_path')) and config.canonical(path)!=config.canonical(expected):
            raise ValueError('native source relative audio path differs: '+sample['id'])
        validate_generation(generation)
        saved[sample['id']]=dict(generation)
    return saved,dict(status='REUSED_COMPLETE_VALIDATED_RAW',directory=config.canonical(directory),rows=len(saved),
        raw_sha256=hashlib.sha256(raw).hexdigest(),config_sha256=common.sha(binding),audio_content_reverified=False,
        config_comparison=config_comparison)
