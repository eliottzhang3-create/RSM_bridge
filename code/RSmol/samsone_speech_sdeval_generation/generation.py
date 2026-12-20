"""Native audio/prefix, FP32 full-prefix greedy and observational controls."""
import time
from . import config as c
from . import storage


def prompt_audit(instance):
    ids = instance._tokenize(c.PROTOCOL['prompt'])['input_ids'][0].cpu().tolist()
    before = instance._tokenize('')['input_ids'][0].cpu().tolist()
    if len(ids) != 7 or 0 in ids or before:
        raise ValueError('requires empty pre-text and exact seven-token fixed prompt')
    return dict(prompt=c.PROTOCOL['prompt'], prompt_token_ids=ids, prompt_sha256=c.sha(ids))


def prefix(instance, path):
    import torch
    from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
    from samsone_stage1.runtime import tensor_fingerprint as fingerprint
    native = instance.model
    recorded, handles = dict(audio_encoder_calls=0, projector_calls=0), []
    def mono(_m, v):
        if v[0].shape[-1] > 480000:
            raise ValueError('over30s input cannot be cropped for this evaluation')
        recorded['resampled_channels'] = int(v[0].shape[0])
        recorded['resampled_frames'] = int(v[0].shape[-1])
    def crop(_m, _v, out):
        recorded['waveform'] = fingerprint(out[0])
        recorded['waveform_mask'] = fingerprint(out[1])
    def encoded(_m, _v, out):
        recorded['audio_encoder_calls'] += 1
        if out[0].shape[1:] != (50, 384) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('requires finite native50x384 audio')
    def projected(_m, _v, out):
        recorded['projector_calls'] += 1
        if out[0].shape[1:] != (50, native.text_model.model.config.hidden_size) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('invalid native projected audio')
    try:
        handles = [instance.to_mono.register_forward_pre_hook(mono), instance.crop_or_pad.register_forward_hook(crop),
            native.audio_encoder.register_forward_hook(encoded), native.projector.register_forward_hook(projected)]
        features = instance._prepare_audio([path])
        feature_sha = {k: fingerprint(v) for k, v in features.items()}
        audio, mask = native.audio_encoder(features)
        audio, mask = native.projector(audio, mask)
        pre = instance._tokenize(''); post = instance._tokenize(c.PROTOCOL['prompt'])
        embeds, mask = native._combine_embeds_for_lm_input(audio, mask,
            {AUDIO_TO_SAMPLE_ASSIGNMENT_KEY: torch.zeros(1, dtype=torch.long, device=instance.device)},
            native.text_model.get_embeddings_from_tokens(pre['input_ids']), pre['attention_mask'], post,
            native.text_model.get_embeddings_from_tokens(post['input_ids']), post['attention_mask'],
            response_mask_batch=None, max_tokens=None)
    finally:
        for h in handles:
            h.remove()
    if (embeds.shape[1] != 59 or mask.shape != (1, 59) or not bool(mask.eq(1).all())
            or recorded['audio_encoder_calls'] != 1 or recorded['projector_calls'] != 1):
        raise ValueError('requires complete SEP/audio50/SEP/prompt7 prefix and one audio/projector call')
    inputs = {k: recorded[k] for k in ('waveform', 'waveform_mask', 'resampled_channels', 'resampled_frames')}
    inputs.update(features=feature_sha, **prompt_audit(instance))
    return embeds, mask, dict(input_fingerprints=inputs, prefix_fingerprint=fingerprint(embeds),
        prefix_mask_fingerprint=fingerprint(mask), prefix_tokens=59, audio_encoder_calls=1, projector_calls=1)


def validate_prefix(instance, embeds, mask, budget):
    import torch
    lm = instance.model.text_model.model
    if (type(budget) is not int or not 1 <= budget <= c.PROTOCOL['max_new_tokens']
            or embeds.ndim != 3 or embeds.shape[0] != 1 or embeds.dtype != torch.float32
            or not bool(torch.isfinite(embeds).all()) or mask.shape != embeds.shape[:2]
            or not bool(mask.eq(1).all()) or embeds.shape[1]+budget > 1024
            or lm.config.max_position_embeddings < embeds.shape[1]+budget
            or lm.config.use_cache or lm.model.gradient_checkpointing or lm.training):
        raise ValueError('invalid batch1 FP32 prefix/1024 bound/no-cache/eval policy')


def greedy(instance, embeds, mask, budget=965, observers=True):
    import torch
    validate_prefix(instance, embeds, mask, budget)
    lm = instance.model.text_model.model; core = lm.model
    expected = c.MODELS[instance._sdeval_model]['schedule']
    trace, norms, gates, handles, ids = [], [], [], [], []
    checked = 0
    def begin(_m, _v, kw):
        trace.clear(); norms.clear(); gates.clear()
        if (kw.get('use_cache') is not False or kw.get('past_key_values') is not None
                or kw['inputs_embeds'].shape[1] != embeds.shape[1]+checked):
            raise ValueError('must recompute entire prefix with no KV')
    def finish(_m, _v, out):
        nonlocal checked
        if (trace != expected or norms != [1] or len(gates) != (2 if instance._sdeval_model == 'token_gate' else 0)
                or out.past_key_values is not None):
            raise ValueError('physical/logical layer, gate or norm trajectory differs')
        checked += 1
    try:
        if observers:
            handles = [lm.register_forward_pre_hook(begin, with_kwargs=True), lm.register_forward_hook(finish),
                       core.norm.register_forward_hook(lambda *_: norms.append(1))]
            for i, layer in enumerate(core.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i)))
            if instance._sdeval_model == 'token_gate':
                handles.append(core.shared_gate.register_forward_hook(lambda *_: gates.append(1)))
        hidden, whole = embeds, mask
        for _ in range(budget):
            out = lm(inputs_embeds=hidden, attention_mask=whole, use_cache=False)
            logits = out.logits[:, -1]
            if logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()) or out.past_key_values is not None:
                raise ValueError('nonfinite/nonFP32/cached last-token logits')
            token = logits.argmax(-1)
            ids.append(int(token[0]))
            if ids[-1] == 0:
                break
            if len(ids) < budget:
                hidden = torch.cat((hidden, instance.model.text_model.get_embeddings_from_tokens(token[:, None])), 1)
                whole = torch.cat((whole, torch.ones_like(whole[:, :1])), 1)
    finally:
        for h in handles:
            h.remove()
    if observers and checked != len(ids):
        raise ValueError('forward observations incomplete')
    return ids, checked


def reference_logits(instance, embeds, mask):
    """Independent explicit per-pass scalar gate equation, original native baseline."""
    import torch
    from transformers.models.llama.modeling_llama import LlamaModel, create_causal_mask
    lm = instance.model.text_model.model; core = lm.model
    if instance._sdeval_model == 'cot':
        hidden = LlamaModel.forward(core, inputs_embeds=embeds, attention_mask=mask, use_cache=False).last_hidden_state
    else:
        positions = torch.arange(embeds.shape[1], device=embeds.device); pos = positions[None]
        causal = create_causal_mask(config=core.config, input_embeds=embeds, attention_mask=mask,
            cache_position=positions, past_key_values=None, position_ids=pos)
        rope = core.rotary_emb(embeds, pos)
        def block(x, i):
            return core.layers[i](x, attention_mask=causal, position_ids=pos, past_key_value=None,
                cache_position=positions, position_embeddings=rope)
        hidden = embeds
        for i in range(13): hidden = block(hidden, i)
        for _ in range(2):
            previous = hidden
            for i in range(13, 28): hidden = block(hidden, i)
            weight = core.shared_gate.linear
            g = torch.sigmoid(torch.nn.functional.linear(hidden, weight.weight, weight.bias))
            hidden = g*hidden+(1-g)*previous
        for i in range(28, 32): hidden = block(hidden, i)
        hidden = core.norm(hidden)
    return lm.lm_head(hidden[:, -1])


def check_reference(instance, embeds, mask):
    import torch
    hidden, whole, error, ids = embeds, mask, 0., []
    for _ in range(3):
        actual = instance.model.text_model.model(inputs_embeds=hidden, attention_mask=whole, use_cache=False).logits[:, -1]
        expected = reference_logits(instance, hidden, whole)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
            raise ValueError('reference argmax differs')
        error = max(error, float((actual-expected).abs().max()))
        token = actual.argmax(-1); ids.append(int(token[0]))
        hidden = torch.cat((hidden, instance.model.text_model.get_embeddings_from_tokens(token[:, None])), 1)
        whole = torch.cat((whole, torch.ones_like(whole[:, :1])), 1)
    return dict(status='PASS', steps=3, max_abs_logit_error=error, argmax_equal=True, ids=ids,
        reference='explicit_scalar_gate_two_pass_equation' if instance._sdeval_model == 'token_gate' else 'original_LlamaModel_no_cache')


def decode(instance, ids):
    text = instance.model.text_model
    mapped = [text.tokens_map[i] for i in ids]
    return mapped, text.tokenizer.decode(mapped, skip_special_tokens=True), text.tokenizer.decode(mapped, skip_special_tokens=False)


def generate(instance, audio_path, *, first=False):
    """Only an audio path enters the model; no transcript/emotion/reference argument."""
    import torch
    from .model import state_fingerprint
    started = time.monotonic()
    with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
        before = state_fingerprint(instance) if first else None
        embeds, mask, metadata = prefix(instance, audio_path)
        reference = check_reference(instance, embeds, mask) if first else None
        ids, checked = greedy(instance, embeds, mask)
        mapped, text, special = decode(instance, ids)
        if first:
            control, _ = greedy(instance, embeds, mask, observers=False)
            if control != ids or decode(instance, control)[1] != text or before != state_fingerprint(instance):
                raise ValueError('observers changed output or inference changed model state')
            metadata['first_sample_check'] = dict(status='PASS', observer_ids_and_text_equal=True,
                model_state_unchanged=True, model_state_sha256=before, full_prefix_reference=reference,
                audio_prefix_reused=True)
    return dict(metadata, generated_token_ids=ids, generated_original_token_ids=mapped,
        generated_text=text, generated_text_with_special_tokens=special,
        checked_forwards=checked, stop_reason='eos_token' if ids[-1] == 0 else 'max_new_tokens',
        eos_generated=ids[-1] == 0, budget_exhausted=ids[-1] != 0,
        generation_seconds=time.monotonic()-started, **storage.parse_reply(text))
