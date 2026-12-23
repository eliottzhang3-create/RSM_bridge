"""Existing durable journal plus per-record multi-audio input validation."""
import json
import re
from samsone_stage1 import common
from . import query
from samsone_eval.storage import output_lock, claim_output, recover, validate_generation
from samsone_eval.storage import Journal as OriginalJournal


def normalized_prompt(prompt):
    value = re.sub(r'[^\x00-\x7F]', '', prompt.lower())
    value = re.sub(r'\s{4,}', ' ', value)
    return re.sub(r'#{3,}', '#', re.sub(r'-{3,}', '-', value))+' answer: '


def validate_inputs(generation, sample, acoustic=None):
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
    present='option_query' in generation or 'acoustic_context' in generation
    if acoustic is not None and present!=acoustic:raise ValueError('saved acoustic/baseline mode differs')
    if present:
        query.validate(generation.get('option_query'),sample,ids)
        context=generation.get('acoustic_context',{})
        samples=context.get('valid_samples');bins=context.get('valid_bins_per_segment')
        if (context.get('version')!='native_single_whisper_masked150_v1' or context.get('raw_encoder_calls')!=1
                or not isinstance(samples,list) or len(samples)!=count
                or any(type(n) is not int or not 1<=n<=480000 for n in samples)
                or bins!=[(n+3199)//3200 for n in samples]):
            raise ValueError('saved acoustic effective length/bin identity differs')
        for name,shape,dtype in [('features',[1,150*count,384],'torch.float32'),('mask',[1,150*count],'torch.bool')]:
            stamp=context.get(name,{})
            if (stamp.get('shape')!=shape or stamp.get('dtype')!=dtype
                    or not re.fullmatch('[0-9a-f]{64}',str(stamp.get('sha256')))):
                raise ValueError('saved acoustic feature/mask fingerprint differs')


class Journal(OriginalJournal):
    def __init__(self,directory,catalog):
        self.acoustic=json.loads((directory/'run_config.json').read_text(encoding='utf-8')).get('acoustic_policy') is not None
        super().__init__(directory,catalog)
        for row,sample in zip(self.rows,catalog):
            validate_inputs(row['generation'],sample,self.acoustic)

    def append(self,sample,generation):
        validate_inputs(generation,sample,self.acoustic)
        return super().append(sample,generation)
