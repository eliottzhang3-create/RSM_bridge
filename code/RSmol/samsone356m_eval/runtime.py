"""FP32 public native generation, complete32-layer observations and cache controls."""
import copy
import time
from samsone_stage1 import audio
from samsone_stage1.runtime import tensor_fingerprint
from . import model


def construct(args,device="cpu",dtype="float32"):
    if dtype!="float32":raise ValueError("comparison evaluation requires FP32")
    return model.construct(args,device=device,dtype=dtype)


def cache_reference(instance,prefix,mask):
    """Native32 prefill and two incremental tokens vs full no-cache forward."""
    import torch
    lm=instance.model.text_model.model
    reference=copy.deepcopy(lm.model).eval()
    reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
    whole=prefix;whole_mask=mask;past=None;max_error=0.;tokens=[]
    try:
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):
            for step in range(3):
                out=lm.model(inputs_embeds=prefix if step==0 else embed,attention_mask=whole_mask,
                             past_key_values=past,use_cache=True)
                past=out.past_key_values
                expected=reference(inputs_embeds=whole,attention_mask=whole_mask,use_cache=False)
                actual_logits=lm.lm_head(out.last_hidden_state[:,-1])
                expected_logits=lm.lm_head(expected.last_hidden_state[:,-1])
                torch.testing.assert_close(actual_logits,expected_logits,rtol=1e-4,atol=1e-4)
                if not torch.equal(actual_logits.argmax(-1),expected_logits.argmax(-1)):
                    raise ValueError('native32 cache/full-recomputation argmax differs')
                if len(past)!=32 or any(past.get_seq_length(i)!=whole.shape[1] for i in range(32)):
                    raise ValueError('native32 KV inventory or lengths differ')
                max_error=max(max_error,float((actual_logits-expected_logits).abs().max()))
                token=actual_logits.argmax(-1);tokens.append(int(token.item()))
                embed=lm.get_input_embeddings()(token[:,None])
                whole=torch.cat((whole,embed),1);whole_mask=torch.cat((whole_mask,torch.ones_like(whole_mask[:,:1])),1)
        return dict(status='PASS',steps=3,reference='native32_LlamaModel_full_no_cache',rtol=1e-4,atol=1e-4,
                    max_abs_logit_error=max_error,argmax_equal=True,probe_ids=tokens)
    finally:del reference


def generate(instance, paths, prompt, *, observers=True, verify_cache=False):
    import torch
    lm = instance.model.text_model.model
    captured, handles, trace = {}, [], []
    metadata = dict(audio=[], audio_backend=dict(audio.BACKEND), checked_forwards=0, audio_encoder_calls=0)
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
        if trace != list(range(32)) or not torch.isfinite(output.logits[:, -1, :]).all():
            raise ValueError(f'invalid native LM trajectory/logits: {trace}')
        if output.logits.dtype != instance.dtype:
            raise ValueError(f'LM logits dtype differs: {output.logits.dtype}')
        cache=output.past_key_values
        if cache is None or len(cache)!=32 or len({cache.get_seq_length(i) for i in range(32)})!=1:
            raise ValueError('native generation requires32 equally long KV slots')
        metadata['checked_forwards'] += 1

    def capture(**kwargs):
        prefix = kwargs['inputs_embeds']
        if prefix.dtype != instance.dtype or not torch.isfinite(prefix).all():
            raise ValueError('native prefix has invalid dtype/values')
        captured['prefix'] = tensor_fingerprint(prefix)
        captured['prefix_attention_mask'] = kwargs['attention_mask'][0].cpu().tolist()
        if verify_cache:captured['cache_reference']=cache_reference(instance,prefix,kwargs['attention_mask'])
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
    if not 1 <= len(ids) <= 100 or (0 in ids and ids.index(0) != len(ids)-1):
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
