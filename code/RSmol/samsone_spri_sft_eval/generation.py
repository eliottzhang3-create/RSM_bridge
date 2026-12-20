"""Isolated original public generation; verify actual loop50 or native30 trajectory."""
import time
from samsone_stage1 import audio
from samsone_stage1.runtime import tensor_fingerprint


def generate(instance, paths, prompt, *, observers=True):
    import torch
    lm = instance.model.text_model.model
    captured, handles, trace = {}, [], []
    metadata = dict(audio=[], audio_backend=dict(audio.BACKEND), checked_forwards=0, audio_encoder_calls=0)
    from .registry import LOOP_TRACE
    from .recurrent import RecurrentDecoder
    loop = isinstance(lm.model, RecurrentDecoder)
    expected_trace = LOOP_TRACE if loop else list(range(30))
    original_generate = lm.generate
    had_override = 'generate' in lm.__dict__
    old_override = lm.__dict__.get('generate')

    def mono_input(_module, values):
        metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]),
                                      resampled_samples=int(values[0].shape[-1])))

    def crop_output(_module, _values, output):
        metadata['audio'][-1]['processed_waveform'] = tensor_fingerprint(output[0])

    def features(_module, _values, output):
        metadata['audio'][-1]['features'] = {key: tensor_fingerprint(value) for key, value in output.items()}

    def encoder(_module, _values, output):
        metadata['audio_encoder_calls'] += 1
        if output[0].shape[1:] != (50, 384) or not torch.isfinite(output[0]).all():
            raise ValueError('native encoder did not return finite 50x384 audio tokens')

    def begin(_module, _values, kwargs):
        trace.clear()
        if kwargs.get('use_cache', lm.config.use_cache) is False:
            raise ValueError('native generation unexpectedly disabled cache')

    def finish(_module, _values, output):
        actual_trace = list(lm.model.last_trace) if loop else list(trace)
        if actual_trace != expected_trace or not torch.isfinite(output.logits[:, -1, :]).all():
            raise ValueError(f'invalid native LM trajectory/logits: {actual_trace}')
        if output.logits.dtype != instance.dtype:
            raise ValueError(f'LM logits dtype differs: {output.logits.dtype}')
        metadata['checked_forwards'] += 1

    def capture(**kwargs):
        prefix = kwargs['inputs_embeds']
        if prefix.dtype != instance.dtype or not torch.isfinite(prefix).all():
            raise ValueError('native prefix has invalid dtype/values')
        captured['prefix'] = tensor_fingerprint(prefix)
        captured['prefix_attention_mask'] = kwargs['attention_mask'][0].cpu().tolist()
        output = original_generate(**kwargs)
        captured['generated_token_ids'] = output[0].detach().cpu().tolist()
        return output

    started = time.monotonic()
    lm.generate = capture
    try:
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono_input),
                        instance.crop_or_pad.register_forward_hook(crop_output),
                        instance.feature_extractor.register_forward_hook(features),
                        instance.model.audio_encoder.register_forward_hook(encoder),
                        lm.register_forward_pre_hook(begin, with_kwargs=True),
                        lm.register_forward_hook(finish)]
            for index, layer in enumerate(lm.model.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=index: trace.append(i)))
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            text = instance(audio=paths, prompt=prompt)
    finally:
        if had_override:
            lm.generate = old_override
        else:
            del lm.generate
        for handle in handles:
            handle.remove()
    ids = captured['generated_token_ids']
    mapped = [instance.model.text_model.tokens_map[i] for i in ids]
    decoded = instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=True)
    if decoded.strip() != text:
        raise ValueError('public API output differs from the native decoded token IDs')
    if len(ids) > 100 or (0 in ids and ids.index(0) != len(ids)-1):
        raise ValueError('generation violates native max100/EOS stopping')
    if observers and (metadata['audio_encoder_calls'] != 1 or metadata['checked_forwards'] != len(ids)):
        raise ValueError('unexpected audio encoder/LM generation call counts')
    normalized = instance._normalise_prompt(prompt) + ' answer: '
    tokens = instance._tokenize(normalized)
    captured.update(generated_original_token_ids=mapped, generated_text=text,
                    generated_text_before_strip=decoded,
                    generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=False),
                    prompt_normalized=normalized, prompt_token_ids=tokens['input_ids'][0].cpu().tolist(),
                    stop_reason='eos_token' if ids and ids[-1] == 0 else 'max_new_tokens',
                    generation_seconds=time.monotonic()-started, **metadata)
    return captured
