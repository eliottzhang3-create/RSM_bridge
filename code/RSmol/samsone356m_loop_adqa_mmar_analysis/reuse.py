"""Read-only validation of complete prior raw generations; never trust PASS alone."""
import hashlib
import json
from samsone_stage1 import common
from samsone_eval.storage import validate_generation
from . import config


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
    for key in ('text_config','whisper_config','feature_extractor_config'):
        if binding.get(key)!=model.get(key):
            raise ValueError('native source model/frontend assets differ: '+key)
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
        raw_sha256=hashlib.sha256(raw).hexdigest(),config_sha256=common.sha(binding),audio_content_reverified=False)
