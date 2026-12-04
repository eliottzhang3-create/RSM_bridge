"""Strict model-only S2 restoration and public native FP32 generation."""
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
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or type(saved.get('total_step')) is not int or saved['total_step'] != registry.STEP
            or saved.get('cursor') != [3, 0] or saved.get('epochs') != 3
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler', 'missing') is not None
            or c.get('recipe') != training.RECIPE or c.get('geometry') != training.geometry(272824)):
        raise ValueError('expected registered S2 route/schema/step12789/cursor[3,0]/FP32 recipe and geometry')
    if saved.get('contract_sha256') != digest(c):
        raise ValueError('saved training contract checksum differs from its recorded contents')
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
                trained_adapters_and_lora_loaded=model != 'full')


def construct(args, device='cpu', dtype='float32'):
    import torch
    if dtype != 'float32':
        raise ValueError('comparable S2 evaluation requires FP32')
    baseline = copy.copy(args); baseline.checkpoint = args.initial_checkpoint
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    lm = instance.model.text_model.model
    if args.model != 'full':
        from samsone356m_s2_l14_25x3_frozen_adapter.recurrent import install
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
    if args.model != 'full':
        from .recurrent import enable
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
                 state_entries=restored['state_entries'], implementation='isolated_Samsone356M_S2_model_only_restore_native_generation',
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(schedule),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(model=args.model, schedule=list(schedule), use_cache=True, cache_slots=len(schedule)))
    if args.model != 'full':
        audit['adapter_config'] = lm.model.adapter_config.to_dict()
    instance._s2_eval_model = args.model
    return instance, audit


def cache_reference(instance, prefix, mask, memory):
    """Prefill + two text increments vs original no-cache training recursion."""
    import torch
    from samsone356m_s2_l14_25x3_frozen_adapter.recurrent import RecurrentDecoder
    lm = instance.model.text_model.model; decoder = lm.model
    # Share existing immutable weights: no second full 356M model on GPU.
    # Reclassify only a shallow module copy; config/use_cache are independent.
    reference = copy.copy(decoder); reference.__class__ = RecurrentDecoder
    reference.config = copy.deepcopy(decoder.config); reference.config.use_cache = False
    reference.__dict__.pop('_eval_memory_kv', None)
    whole = prefix; whole_mask = mask; past = None; max_error = 0.; ids = []
    try:
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            for step in range(3):
                cached = decoder(inputs_embeds=prefix if step == 0 else embed,
                    attention_mask=whole_mask, past_key_values=past, use_cache=True, whisper_memory=memory)
                past = cached.past_key_values
                full = reference(inputs_embeds=whole, attention_mask=whole_mask, use_cache=False, whisper_memory=memory)
                actual = lm.lm_head(cached.last_hidden_state[:, -1]); expected = lm.lm_head(full.last_hidden_state[:, -1])
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
                if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
                    raise ValueError('Frozen Adapter cache/reference greedy token differs')
                max_error = max(max_error, float((actual - expected).abs().max()))
                token = actual.argmax(-1); ids.append(int(token.item()))
                embed = lm.get_input_embeddings()(token[:, None])
                whole = torch.cat((whole, embed), 1)
                whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
        return dict(status='PASS', reference=RecurrentDecoder.__module__ + '.RecurrentDecoder_no_cache',
                    steps=3, max_abs_logit_error=max_error, rtol=1e-4, atol=1e-4, argmax_equal=True, probe_ids=ids)
    finally:
        del reference


def generate(instance, paths, prompt, *, observers=True, verify_cache=False):
    if instance._s2_eval_model == 'full':
        return native.generate(instance, paths, prompt, observers=observers, verify_cache=verify_cache)
    import torch
    from samsone356m_s2_l14_25x3_frozen_adapter.adapters import pool_blocks
    lm = instance.model.text_model.model; decoder = lm.model
    if hasattr(decoder, '_eval_memory_kv'):
        raise ValueError('stale/nested generation memory context')
    captured, handles, blocks, trace, norms = {}, [], [], [], []
    metadata = dict(audio=[], audio_backend=dict(audio.BACKEND), checked_forwards=0,
                    audio_encoder_calls=0, logical_layers=56, cache_slots=56)
    original = lm.generate; had = 'generate' in lm.__dict__; old = lm.__dict__.get('generate')

    def mono(_m, values):
        metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]), resampled_samples=int(values[0].shape[-1])))

    def crop(_m, _v, out):
        metadata['audio'][-1]['processed_waveform'] = tensor_fingerprint(out[0])

    def features(_m, _v, out):
        metadata['audio'][-1]['features'] = {k:tensor_fingerprint(v) for k, v in out.items()}

    def raw_block(_m, _v, out, index):
        if index != len(blocks):
            raise ValueError('Whisper raw blocks repeated/out of order')
        blocks.append((out[0] if isinstance(out, tuple) else out).detach())

    def encoder(_m, _v, out):
        metadata['audio_encoder_calls'] += 1
        width = decoder.adapter_config.audio_width
        if metadata['audio_encoder_calls'] != 1 or out[0].shape[1:] != (50, width) or not torch.isfinite(out[0]).all():
            raise ValueError('invalid/repeated native audio encoder output')

    def begin(_m, _v, kw):
        trace.clear(); norms.clear()
        if not kw.get('use_cache', lm.config.use_cache):
            raise ValueError('native generation disabled cache')

    def finish(_m, _v, out):
        if (trace != list(registry.MODELS[instance._s2_eval_model]['schedule']) or len(norms) != 1
                or decoder.last_entry_trace != (2, 3) or len(decoder.last_mixer_trace) != 24
                or decoder.last_audio_trace != ((1, 2, 3) if decoder.last_prefill else ())
                or decoder.last_cache_trace != tuple(range(56)) or len(set(decoder.last_cache_lengths)) != 1
                or out.logits.dtype != torch.float32 or not torch.isfinite(out.logits[:, -1]).all()):
            raise ValueError('invalid Frozen Adapter56/entry2/mixer24/audio/cache trajectory')
        metadata['checked_forwards'] += 1

    def capture(**kw):
        prefix = kw['inputs_embeds']; mask = kw['attention_mask']
        if prefix.dtype != torch.float32 or not torch.isfinite(prefix).all():
            raise ValueError('invalid native FP32 prefix')
        memory = pool_blocks(blocks, decoder.adapter_config.memory_tokens)
        if memory.shape != (1, 4, decoder.adapter_config.memory_tokens, decoder.adapter_config.audio_width) or not torch.isfinite(memory).all():
            raise ValueError('aligned four-block Whisper memory differs')
        captured.update(prefix=tensor_fingerprint(prefix), prefix_attention_mask=mask[0].cpu().tolist(),
                        whisper_memory=tensor_fingerprint(memory), whisper_raw_blocks=[tensor_fingerprint(b) for b in blocks])
        if verify_cache:
            captured['cache_reference'] = cache_reference(instance, prefix, mask, memory)
        decoder._eval_memory_kv = decoder.adapters.entry.cross_attention.prepare(decoder.adapters.whisper(memory))
        try:
            output = original(**kw)
            captured['generated_token_ids'] = output[0].cpu().tolist()
            return output
        finally:
            del decoder._eval_memory_kv

    started = time.monotonic(); lm.generate = capture
    try:
        whisper = instance.model.audio_encoder.encoder.encoder.layers
        if len(whisper) != 4:
            raise ValueError('exactly four raw Whisper blocks required')
        # These hooks supply model inputs, including when observations are off.
        handles = [block.register_forward_hook(lambda m, v, o, i=i:raw_block(m, v, o, i)) for i, block in enumerate(whisper)]
        handles.append(instance.model.audio_encoder.register_forward_hook(encoder))
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono), instance.crop_or_pad.register_forward_hook(crop),
                        instance.feature_extractor.register_forward_hook(features), lm.register_forward_pre_hook(begin, with_kwargs=True),
                        lm.register_forward_hook(finish), decoder.norm.register_forward_hook(lambda *_:norms.append(1))]
            for i, layer in enumerate(decoder.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=i:trace.append(i)))
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            text = instance(audio=paths, prompt=prompt)
    finally:
        if had: lm.generate = old
        else: del lm.generate
        for handle in handles: handle.remove()
        decoder.__dict__.pop('_eval_memory_kv', None)
        blocks.clear()
    ids = captured['generated_token_ids']; mapped = [instance.model.text_model.tokens_map[i] for i in ids]
    decoded = instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=True)
    if decoded.strip() != text or not 1 <= len(ids) <= 100 or (0 in ids and ids.index(0) != len(ids)-1):
        raise ValueError('native generation decode/max100/EOS differs')
    if observers and metadata['checked_forwards'] != len(ids):
        raise ValueError('native LM generation call counts differ')
    normalized = instance._normalise_prompt(prompt) + ' answer: '
    captured.update(generated_original_token_ids=mapped, generated_text=text, generated_text_before_strip=decoded,
        generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=False),
        prompt_normalized=normalized, prompt_token_ids=instance._tokenize(normalized)['input_ids'][0].cpu().tolist(),
        stop_reason='eos_token' if ids[-1] == 0 else 'max_new_tokens', generation_seconds=time.monotonic()-started, **metadata)
    return captured
