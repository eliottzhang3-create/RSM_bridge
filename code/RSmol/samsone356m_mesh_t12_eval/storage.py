"""Durable journal with exact-model, frontend and learned-encoder evidence."""
import json
import re
from samsone_eval.storage import output_lock, claim_output, recover, validate_generation
from samsone_eval.storage import Journal as OriginalJournal
from . import registry


def normalized_prompt(prompt):
    value = re.sub(r'[^\x00-\x7F]', '', prompt.lower())
    value = re.sub(r'\s{4,}', ' ', value)
    return re.sub(r'#{3,}', '#', re.sub(r'-{3,}', '-', value))+' answer: '


def stamp(value, shape=None):
    return (isinstance(value, dict) and value.get('dtype') == 'torch.float32'
            and (shape is None or value.get('shape') == shape)
            and re.fullmatch('[0-9a-f]{64}', str(value.get('sha256'))))


def validate_inputs(generation, sample, model=None, encoder_sha=None):
    validate_generation(generation)
    count = len(sample.get('audio_paths', [None]))
    ids, audio = generation.get('prompt_token_ids'), generation.get('audio')
    prefix = generation.get('prefix', {}).get('shape')
    key = generation.get('model_variant')
    if (key not in registry.MODELS or model is not None and key != model
            or generation.get('checkpoint_step') != 4264 or generation.get('model_policy_sha256') != registry.policy_sha(key)
            or not re.fullmatch('[0-9a-f]{64}', str(generation.get('encoder_weight_sha256')))
            or encoder_sha is not None and generation.get('encoder_weight_sha256') != encoder_sha):
        raise ValueError('saved exact model/checkpoint/policy/encoder identity differs')
    if (not isinstance(ids, list) or not ids or any(type(i) is not int or not 1 <= i < 34111 for i in ids)
            or generation.get('prompt_normalized') != normalized_prompt(sample['prompt'])
            or generation.get('audio_count') != count or not isinstance(audio, list) or len(audio) != count
            or generation.get('audio_encoder_calls') != 1 or generation.get('raw_encoder_calls') != 1
            or generation.get('projector_calls') != 1
            or generation.get('checked_forwards') != len(generation['generated_token_ids'])
            or not isinstance(prefix, list) or len(prefix) != 3 or prefix[:2] != [1, 1+51*count+len(ids)]
            or type(prefix[2]) is not int or prefix[2] <= 0
            or not stamp(generation.get('raw_whisper_output'), [count, 1500, 384])
            or not stamp(generation.get('native50_output'), [count, 50, 384])
            or not stamp(generation.get('projector_output'), [count, 50, prefix[2]])
            or any(k in generation for k in ('option_query', 'acoustic_context'))):
        raise ValueError('saved native multi-audio/prompt/prefix/Whisper metadata differs')
    expected = dict(off=105, on=105, restored_inactive=True) if registry.MODELS[key]['lora'] else None
    if generation.get('lora_trace') != expected:
        raise ValueError('saved second-Core-only LoRA trace differs')
    for item in audio:
        if (type(item.get('resampled_channels')) is not int or item['resampled_channels'] < 1
                or type(item.get('resampled_samples')) is not int or item['resampled_samples'] < 1
                or not stamp(item.get('processed_waveform'), [1, 480000])
                or not isinstance(item.get('features'), dict) or not item['features']):
            raise ValueError('saved native waveform/features metadata invalid')


class Journal(OriginalJournal):
    def __init__(self, directory, catalog):
        config = json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
        self.model, self.encoder_sha = config.get('model'), config.get('encoder_weight_sha256')
        if self.model not in registry.MODELS or not re.fullmatch('[0-9a-f]{64}', str(self.encoder_sha)):
            raise ValueError('journal model/encoder identity required')
        super().__init__(directory, catalog)
        for row, sample in zip(self.rows, catalog):
            validate_inputs(row['generation'], sample, self.model, self.encoder_sha)

    def append(self, sample, generation):
        validate_inputs(generation, sample, self.model, self.encoder_sha)
        return super().append(sample, generation)
