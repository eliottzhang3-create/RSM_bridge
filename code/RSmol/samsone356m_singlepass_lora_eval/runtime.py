"""Strict schema7 restoration and unchanged public FP32 native32 generation."""
import copy
import importlib
import time
from samsone_stage1 import common, audio
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_eval import runtime as native
from . import registry

def checkpoint_contract(saved, model):
    from mizar_s3_data_prepare.io_utils import digest
    spec = registry.MODELS[model]
    training = importlib.import_module(spec['package'] + '.contract')
    c = saved.get('contract', {})
    g = c.get('geometry', {})
    rows = g.get('rows')
    expected_geometry = training.geometry(rows) if type(rows) is int and rows > 0 else None
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or type(saved.get('total_step')) is not int or saved['total_step'] != registry.STEP
            or saved.get('cursor') != [training.EPOCHS, 0] or saved.get('epochs') != training.EPOCHS
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler', 'missing') is not None or c.get('recipe') != training.RECIPE
            or expected_geometry is None or g != expected_geometry or g['total_steps'] != registry.STEP):
        raise ValueError('registered route/schema/complete step/cursor/FP32 recipe and actual geometry differ')
    if saved.get('contract_sha256') != digest(c):
        raise ValueError('saved training contract checksum differs from its recorded contents')
    adapters = importlib.import_module(spec['package'] + '.adapters')
    if saved.get('adapter_config') != adapters.AdapterConfig().to_dict():
        raise ValueError('singlepass primary LoRA configuration differs')
    return dict(route=saved['route'], schema_version=saved['schema_version'], step=saved['total_step'],
                cursor=saved['cursor'], geometry=c['geometry'], training_data_format=c['recipe']['training_data_format'],
                training_code_recorded=c.get('code'), training_contract_sha_recorded=saved['contract_sha256'],
                training_dataset_seal_recorded=c.get('dataset_seal'), training_sha_gate=False,
                training_dataset_checked=False, optimizer_restored=False, rng_restored=False)


def restore_state(audio_lm, saved, model):
    import torch
    from mizar_s3_data_prepare.io_utils import digest
    trainable = importlib.import_module(registry.MODELS[model]['package'] + '.model').trainable_name
    state = saved.get('state_dict')
    if not isinstance(state, dict) or not state or not all(k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* model state required')
    stripped = {k.removeprefix('audio_lm.'):v for k, v in state.items()}
    current = audio_lm.state_dict()
    if set(stripped) != set(current):
        raise ValueError(f'model inventory differs: missing={sorted(set(current)-set(stripped))}, extra={sorted(set(stripped)-set(current))}')
    frozen = {}
    for name, value in stripped.items():
        target = current[name]
        if (not torch.is_tensor(value) or value.shape != target.shape or value.dtype != target.dtype
                or value.is_floating_point() and value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise ValueError('model tensor shape/dtype/finite differs: ' + name)
        if not trainable('audio_lm.' + name):
            if not torch.equal(value, target):
                raise ValueError('frozen original state changed: ' + name)
            frozen['audio_lm.' + name] = tensor_fingerprint(value)
    if saved.get('frozen_sha256') != digest(frozen):
        raise ValueError('frozen checkpoint checksum differs from original initialization')
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight',
               'text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]], stripped[n]) for n in aliases):
        raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped, strict=True)
    if any(not torch.equal(v, stripped[n]) for n, v in audio_lm.state_dict().items()):
        raise ValueError('restored model values differ')
    if audio_lm.text_model.embedding_layer.weight is not audio_lm.text_model.model.lm_head.weight:
        raise ValueError('native embedding/head Parameter tie lost')
    return dict(state_entries=len(stripped), strict_load=True, loaded_values_exact=True,
                frozen_original_state_verified=True, frozen_sha256=saved['frozen_sha256'], tied_weights=True,
                trained_added_state_loaded=True)


def construct(args, device='cpu', dtype='float32'):
    import torch
    if dtype != 'float32':
        raise ValueError('comparable S2 evaluation requires FP32')
    baseline = copy.copy(args); baseline.checkpoint = args.initial_checkpoint
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    lm = instance.model.text_model.model
    install = importlib.import_module(registry.MODELS[args.model]['package'] + '.recurrent').install
    lm.config.use_cache = False
    install(lm)
    before = args.checkpoint.stat()
    signature = (before.st_size, before.st_mtime_ns)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model)
    if saved['contract'].get('initialization', {}).get('sha256') != audit['checkpoint_sha256']:
        raise ValueError('training initialization differs from the supplied released Samsone356M checkpoint')
    restored.update(restore_state(instance.model, saved, args.model))
    del saved
    trained_sha = common.file_sha(args.checkpoint)
    after = args.checkpoint.stat()
    if signature != (after.st_size, after.st_mtime_ns):
        raise ValueError('checkpoint changed while loading/hashing')
    from .decoder import enable
    enable(lm)
    lm.config.use_cache = True; lm.generation_config.use_cache = True
    instance.device = torch.device(device); instance.dtype = torch.float32
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device); torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('complete inference model must be eval/frozen/FP32')
    schedule = registry.MODELS[args.model]['schedule']
    initial_sha = audit['checkpoint_sha256']
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=trained_sha,
                 initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=initial_sha,
                 destination_dtype='float32', source_dtypes=['torch.float32'], s2_restore=restored,
                 state_entries=restored['state_entries'], implementation='singlepass_schema7_model_only_restore_native32_cache',
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(schedule),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(model=args.model, schedule=list(schedule), use_cache=True, cache_slots=len(schedule)))
    audit['adapter_config'] = lm.model.adapter_config.to_dict()
    audit['execution'].update(final_norm_calls=1, primary_banks=224, loop_banks=0,
        lora_merge=False, traversal='layers0..31 once; native causal positions and KV')
    instance._s2_eval_model = args.model
    return instance, audit



def audit_inputs(instance, args, catalog):
    from samsone356m_adqa_eval.runtime import audit_inputs as native_text_audit
    from samsone356m_suffix_kv_eval.split import for_instance
    result = native_text_audit(instance, args, catalog)
    # Only the first training-reference probe needs a Question boundary.
    # Production inference never splits or applies the training500 limit.
    first = for_instance(instance, catalog[0]['prompt'], catalog[0]['question'])
    result['first_reference_prefix_length'] = first['prefix_length']
    result['training_decoder_reference_width_limit'] = 1000
    return result


def cache_reference(instance, prefix, mask, prefix_length):
    """Native KV vs the actual training SinglePassDecoder on prefill + two tokens."""
    import torch
    from samsone356m_s2_singlepass_lora_baseline.recurrent import SinglePassDecoder
    lm = instance.model.text_model.model
    reference = copy.copy(lm.model)
    reference.__class__ = SinglePassDecoder
    reference.config = copy.deepcopy(lm.model.config)
    reference.config.use_cache = False
    reference.collect_diagnostics = False
    whole, whole_mask, past, max_error, tokens = prefix, mask, None, 0., []
    try:
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            for step in range(3):
                cached = lm.model(inputs_embeds=prefix if step == 0 else embed,
                    attention_mask=whole_mask, past_key_values=past, use_cache=True)
                past = cached.past_key_values
                full = reference(inputs_embeds=whole, attention_mask=whole_mask,
                    prefix_length=prefix_length, use_cache=False)
                actual = lm.lm_head(cached.last_hidden_state[:, -1])
                expected = lm.lm_head(full.last_hidden_state[:, -1])
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
                if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
                    raise ValueError('singlepass native cache/training decoder argmax differs')
                if len(past) != 32 or any(past.get_seq_length(i) != whole.shape[1] for i in range(32)):
                    raise ValueError('singlepass cache must have32 equal complete histories')
                max_error = max(max_error, float((actual-expected).abs().max()))
                token = actual.argmax(-1); tokens.append(int(token.item()))
                embed = lm.get_input_embeddings()(token[:, None])
                whole = torch.cat((whole, embed), 1)
                whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
        return dict(status='PASS', steps=3, reference='schema7_training_SinglePassDecoder_full_no_cache',
            max_abs_logit_error=max_error, rtol=1e-4, atol=1e-4, argmax_equal=True,
            probe_ids=tokens, shared_immutable_parameters=True)
    finally:
        del reference


def generate(instance, paths, prompt, *, question=None, observers=True, verify_cache=False):
    import torch
    lm = instance.model.text_model.model
    captured, handles, trace, norms = {}, [], [], []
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
        norms.clear()
        if kwargs.get('use_cache', lm.config.use_cache) is False:
            raise ValueError('native generation unexpectedly disabled cache')

    def finish(_module, _values, output):
        if trace != list(range(32)) or len(norms) != 1 or not torch.isfinite(output.logits[:, -1, :]).all():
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
        if verify_cache:
            from samsone356m_suffix_kv_eval.split import for_instance
            boundary = for_instance(instance, prompt, question)
            captured['cache_reference'] = cache_reference(instance, prefix, kwargs['attention_mask'], boundary['prefix_length'])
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
                        lm.register_forward_hook(finish),
                        lm.model.norm.register_forward_hook(lambda *_:norms.append(1))]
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
