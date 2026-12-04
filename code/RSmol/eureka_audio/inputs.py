"""Pinned native template expansion with an explicit SoundFile frontend."""
from . import common, audio
from .reference_api import EurekaAudio

class NativeInputs(EurekaAudio):
    def __init__(self, processor, model_dir):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.mel_filter_path = str(model_dir/'mel_filters.npz')
        self.audio_placeholder_id = common.TOKENS['<|audio_pad|>']
        self.audio_start_id = common.TOKENS['<|audio_start|>']
        self.audio_end_id = common.TOKENS['<|audio_end|>']

    def _process_audio_info(self, messages):
        info, mels, frames = [], [], []
        for msg in messages:
            for item in msg['content']:
                if item['type'] == 'audio_url':
                    mel, count, detail = audio.process(item['audio_url']['url'], self.mel_filter_path)
                    mels.append(mel); frames.append(count); info.append(detail)
        if len(frames) != 1:
            raise ValueError('one audio per question is required')
        self.audio_info = info[0]
        return mels, frames, sum(frames)

    def prepare(self, path, prompt):
        import torch
        messages = [{'role': 'user', 'content': [
            {'type': 'audio_url', 'audio_url': {'url': str(path)}},
            {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                   tokenize=False, enable_thinking=False)
        placeholder = '<|audio_start|><|audio_pad|><|audio_end|>'
        if text.count(placeholder) != 1:
            raise ValueError('native template must contain exactly one audio placeholder')
        result = self._prepare_inputs(messages)
        ids, types, mel = result['input_ids'], result['token_type_ids'], result['mels']
        positions = (types[0] == 3).nonzero().flatten().tolist()
        n = self.audio_info['audio_tokens']
        if (ids.shape != types.shape or len(positions) != n or not positions
                or positions != list(range(positions[0], positions[0]+n))
                or not torch.all(ids[types == 3] == self.audio_placeholder_id)
                or ids[0, positions[0]-1].item() != self.audio_start_id
                or ids[0, positions[-1]+1].item() != self.audio_end_id
                or mel.ndim != 3 or tuple(mel.shape[1:]) != (128, 3000)
                or not torch.isfinite(mel).all()):
            raise ValueError('native audio/text expansion inconsistent')
        return result, dict(template_text=text, prompt_token_ids=ids[0].tolist(),
                            token_type_ids=types[0].tolist(), audio_positions=positions,
                            mel_shape=list(mel.shape), **self.audio_info)
