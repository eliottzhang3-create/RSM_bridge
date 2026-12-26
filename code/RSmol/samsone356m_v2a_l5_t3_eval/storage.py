"""Existing durable journal plus per-record multi-audio input validation."""
import json
import re
from samsone_stage1 import common
from . import query,repool_query,registry
from samsone_eval.storage import output_lock, claim_output, recover, validate_generation
from samsone_eval.storage import Journal as OriginalJournal


def normalized_prompt(prompt):
    value = re.sub(r'[^\x00-\x7F]', '', prompt.lower())
    value = re.sub(r'\s{4,}', ' ', value)
    return re.sub(r'#{3,}', '#', re.sub(r'-{3,}', '-', value))+' answer: '


def validate_inputs(generation, sample, acoustic=None, encoder_sha=None):
    validate_generation(generation)
    count = len(sample.get('audio_paths',[None]))
    ids = generation.get('prompt_token_ids')
    audio = generation.get('audio')
    prefix = generation.get('prefix', {}).get('shape')
    if (not isinstance(ids,list) or not ids or any(type(i) is not int or not 1 <= i < 34111 for i in ids)
            or generation.get('prompt_normalized') != normalized_prompt(sample['prompt'])
            or generation.get('audio_count') != count or not isinstance(audio,list) or len(audio) != count
            or generation.get('audio_encoder_calls') != 1 or generation.get('checked_forwards') != len(generation['generated_token_ids'])
            or not isinstance(prefix,list) or len(prefix) != 3 or prefix[:2] != [1,1+51*count+len(ids)]
            or type(prefix[2]) is not int or prefix[2] <= 0):
        raise ValueError('saved multi-audio/prompt/prefix/native-encoder/forward metadata differs')
    for item in audio:
        waveform = item.get('processed_waveform', {})
        if (type(item.get('resampled_channels')) is not int or item['resampled_channels'] < 1
                or type(item.get('resampled_samples')) is not int or item['resampled_samples'] < 1
                or waveform.get('shape') != [1,480000] or waveform.get('dtype') != 'torch.float32'
                or not re.fullmatch('[0-9a-f]{64}',str(waveform.get('sha256')))
                or not isinstance(item.get('features'),dict) or not item['features']):
            raise ValueError('saved native per-clip waveform/features metadata invalid')
    if acoustic is not None and acoustic not in registry.MODELS:raise ValueError('exact checkpoint key required for saved record validation')
    variant=generation.get('model_variant');step=generation.get('checkpoint_step')
    key=next((k for k,s in registry.MODELS.items() if (s['variant'],s['step'])==(variant,step)),None)
    if (key is None or acoustic is not None and key!=acoustic
            or generation.get('branch_policy_sha256')!=common.sha(registry.MODELS[key]['repool'])
            or generation.get('model_policy_sha256')!=registry.policy_sha(key)
            or not re.fullmatch('[0-9a-f]{64}',str(generation.get('encoder_weight_sha256')))
            or encoder_sha is not None and generation.get('encoder_weight_sha256')!=encoder_sha
            or generation.get('logical_layers')!=len(registry.MODELS[key]['schedule'])
            or generation.get('lora_trace')!=(dict(off=105,on=105,restored_inactive=True) if registry.MODELS[key]['lora'] else None)
            or generation.get('projector_calls')!=1):
        raise ValueError('saved generation variant/checkpoint step/branch policy differs')
    projected=generation.get('projector_output',{})
    if (projected.get('shape')!=[count,50,prefix[2]] or projected.get('dtype')!='torch.float32'
            or not re.fullmatch('[0-9a-f]{64}',str(projected.get('sha256')))):
        raise ValueError('saved single batched P1 output differs')
    validate_repool(generation,sample,ids,count)


class Journal(OriginalJournal):
    def __init__(self,directory,catalog):
        config=json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
        self.acoustic=config.get('model')
        self.encoder_sha=config.get('encoder_weight_sha256')
        if self.acoustic not in registry.MODELS:raise ValueError('unknown journal checkpoint identity')
        if not re.fullmatch('[0-9a-f]{64}',str(self.encoder_sha)):raise ValueError('journal encoder identity required')
        super().__init__(directory,catalog)
        for row,sample in zip(self.rows,catalog):
            validate_inputs(row['generation'],sample,self.acoustic,self.encoder_sha)

    def append(self,sample,generation):
        validate_inputs(generation,sample,self.acoustic,self.encoder_sha)
        return super().append(sample,generation)


def validate_repool(generation,sample,ids,count):
    repool_query.validate(generation.get('option_query'),sample,ids)
    context=generation.get('acoustic_context',{});samples=context.get('valid_samples')
    if (context.get('version')!='native_single_whisper_local30_repool_v1' or context.get('raw_encoder_calls')!=1
            or not isinstance(samples,list) or len(samples)!=count or any(type(n) is not int or not 1<=n<=480000 for n in samples)
            or context.get('valid_frames_per_segment')!=[(n+319)//320 for n in samples]):
        raise ValueError('saved Joint4 sample/frame mask differs')
    for name,shape,dtype in [('audio_raw',[count,1500,384],'torch.float32'),('audio_valid_frames',[count,1500],'torch.bool'),
            ('audio_average',[count,50,384],'torch.float32'),('audio_assignment',[count],'torch.int64'),('audio_positions',[count,50],'torch.int64')]:
        stamp=context.get(name,{})
        if stamp.get('shape')!=shape or stamp.get('dtype')!=dtype or not re.fullmatch('[0-9a-f]{64}',str(stamp.get('sha256'))):
            raise ValueError('saved Joint4 raw/native50/mapping fingerprint differs: '+name)
