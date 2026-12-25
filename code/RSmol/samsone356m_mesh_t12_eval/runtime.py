"""Strict model-only restore; plain MeSH or second-pass-only LoRA, full-prefix decoding."""
import copy
import importlib
import re
import time
from samsone_stage1 import common, audio
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_eval import runtime as native
from . import registry


def training_modules(model):
    package = registry.MODELS[model]['package']
    return importlib.import_module(package+'.contract'), importlib.import_module(package+'.model')


def checkpoint_contract(saved, model):
    training, _ = training_modules(model)
    spec, expected = registry.MODELS[model], registry.CONTRACTS[model]
    if not isinstance(saved, dict) or not isinstance(saved.get('contract'), dict):
        raise ValueError('complete T1/T2 checkpoint contract required')
    c = saved['contract']
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or saved.get('stage') != spec['stage'] or type(saved.get('total_step')) is not int
            or saved['total_step'] != 4264 or saved.get('cursor') != [2, 0] or saved.get('epochs') != 2
            or saved.get('text_epochs') != [1, 2] or saved.get('precision') != 'float32'
            or saved.get('autocast') is not False or saved.get('grad_scaler', 'missing') is not None
            or c.get('recipe') != expected['recipe'] or training.RECIPE != expected['recipe']
            or c.get('geometry') != expected['geometry'] or c.get('context_limit') != 8192
            or c.get('code') != expected['training_code']
            or not re.fullmatch('[0-9a-f]{64}', str(c.get('dataset_seal')))
            or saved.get('scheduler') != expected['scheduler']
            or any(k in c for k in ('base_initialization', 'continuation')) or 'training_phase' in saved):
        raise ValueError('exact registered two-epoch final4264 recipe/code/geometry/scheduler required; no Joint4 phase')
    if saved.get('contract_sha256') != training.digest(c):
        raise ValueError('saved training contract checksum differs')
    source = registry.source_fields(model, c.get('initialization'))
    return dict(status='REGISTERED_STAGE2_CONTRACT_PASS', route=spec['route'], schema_version=spec['schema'],
        stage=spec['stage'], step=4264, cursor=[2, 0], geometry=c['geometry'], scheduler_recorded=saved['scheduler'],
        training_contract_sha_recorded=saved['contract_sha256'], training_code_recorded=c['code'],
        training_dataset_seal_recorded=c['dataset_seal'], **source, **registry.training_fields(model, c['recipe']),
        training_dataset_checked=False, stage1_checkpoint_loaded=False, optimizer_restored=False,
        scheduler_restored=False, rng_restored=False, training_cursor_restored=False)


def audit_architecture(lm, model):
    import torch
    from transformers import __version__
    spec = registry.MODELS[model]
    training, _ = training_modules(model)
    module = importlib.import_module(spec['package']+'.recurrent')
    core = lm.model
    if (__version__ != '4.54.1' or len(core.layers) != 32 or len({id(m) for m in core.layers}) != 32
            or type(core) is not module.MeshDecoder or tuple(core.routers) != registry.ROUTERS
            or tuple(training.TRACE) != spec['schedule'] or training.RECIPE != registry.CONTRACTS[model]['recipe']
            or set(dict(core.named_children())) != {'embed_tokens', 'layers', 'norm', 'rotary_emb', 'routers'}
            or core._parameters or core._buffers
            or any(tuple(r.weight.shape) != (5, lm.config.hidden_size) or tuple(r.bias.shape) != (5,) for r in core.routers.values())):
        raise ValueError('exact native32/shared Core14-28/R2M5/six routers decoder required')
    added = sum(p.numel() for p in core.routers.parameters())
    count = 0
    if spec['lora']:
        lora = importlib.import_module(spec['package']+'.lora')
        added += lora.validate(core)
        count = sum(isinstance(m, lora.Loop2Linear) for m in core.modules())
        if count != 105 or training.LORA != spec['lora']:
            raise ValueError('exact 105 Loop2-only r8/alpha16 adapter modules required')
    else:
        targets = registry.MODELS['t2_loop2_lora_r8']['lora']['targets']
        if any(type(layer.get_submodule(n)) is not torch.nn.Linear for layer in core.layers for n in targets):
            raise ValueError('T1 requires native Linear projections without LoRA')
    if lm.config.hidden_size == 960 and added != spec['added_parameters']:
        raise ValueError('production added parameter count differs')
    return dict(kind='mesh', physical_layers=32, logical_layers=47, loops=2, memory_slots=5,
        router_count=6, added_parameters=added, lora_modules=count, lora_policy=spec['lora'])


def encoder_identity(audio_lm):
    return common.sha({n: tensor_fingerprint(v) for n, v in audio_lm.audio_encoder.state_dict().items()})


def audit_encoder(audio_lm, model):
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    encoder = audio_lm.audio_encoder.encoder.encoder
    if not isinstance(encoder, WhisperEncoder) or len(encoder.layers) != 4:
        raise ValueError('four-block native WhisperEncoder required')
    count = sum(p.numel() for p in encoder.layers[3].parameters())
    if audio_lm.text_model.model.config.hidden_size == 960 and count != 1774080:
        raise ValueError('production Whisper block3 parameter inventory differs')
    return dict(encoder_blocks=4, trained_last_block=bool(registry.MODELS[model]['audio_last1']),
                last_block_parameters=count, output_layer_norm_trained=False)


def restore_state(audio_lm, saved, model):
    import torch
    audit_architecture(audio_lm.text_model.model, model)
    audit_encoder(audio_lm, model)
    training, implementation = training_modules(model)
    state = saved.get('state_dict')
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* model state required')
    stripped = {k.removeprefix('audio_lm.'): v for k, v in state.items()}
    current = audio_lm.state_dict()
    if set(stripped) != set(current):
        raise ValueError('complete model state inventory differs')
    frozen, learned_audio_changed = {}, []
    for name, value in stripped.items():
        target = current[name]
        if (not torch.is_tensor(value) or value.shape != target.shape or value.dtype != target.dtype
                or value.is_floating_point() and value.dtype != torch.float32 or not bool(torch.isfinite(value).all())):
            raise ValueError('model tensor shape/dtype/finite differs: '+name)
        full = 'audio_lm.'+name
        if not implementation.trainable_name(full):
            if not torch.equal(value, target):
                raise ValueError('frozen published state changed: '+name)
            frozen[full] = tensor_fingerprint(value)
        elif name.startswith('audio_encoder.') and not torch.equal(value, target):
            learned_audio_changed.append(name)
    if saved.get('frozen_sha256') != training.digest(frozen):
        raise ValueError('training-specific frozen state checksum differs')
    groups = {name: [] for name in training.PEAKS}
    for name, parameter in audio_lm.named_parameters():
        full = 'audio_lm.'+name
        if implementation.trainable_name(full):
            groups[implementation.parameter_role(full, parameter)].append(dict(name=full, shape=list(parameter.shape), dtype=str(parameter.dtype)))
    if saved.get('optimizer_inventory') != list(groups.values()):
        raise ValueError('named training parameter inventory differs')
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight', 'text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]], stripped[n]) for n in aliases):
        raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped, strict=True)
    if any(not torch.equal(v, stripped[n]) for n, v in audio_lm.state_dict().items()):
        raise ValueError('loaded values differ from complete target checkpoint')
    lm = audio_lm.text_model.model
    if not (audio_lm.text_model.embedding_layer.weight is lm.lm_head.weight is lm.get_input_embeddings().weight):
        raise ValueError('embedding/head parameter tie lost')
    return dict(state_entries=len(stripped), strict_load=True, loaded_values_exact=True,
        named_parameter_inventory_verified=True, named_groups=len(groups), frozen_original_state_verified=True,
        frozen_sha256=saved['frozen_sha256'], tied_weights=True, trained_routers_loaded=True, optimizer_created=False,
        learned_audio_tensors_changed_from_published=learned_audio_changed)


def construct(args, device='cpu', dtype='float32'):
    import torch
    if dtype != 'float32':
        raise ValueError('evaluation requires FP32')
    training, _ = training_modules(args.model)
    initial = training.identity(args.initial_checkpoint)
    if initial['sha256'] != registry.PUBLISHED_SHA256:
        raise ValueError('original published Samsone356M reference required')
    baseline = copy.copy(args)
    baseline.checkpoint = args.initial_checkpoint
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    if training.identity(args.initial_checkpoint) != initial or audit['checkpoint_sha256'] != initial['sha256']:
        raise ValueError('published reference changed during construction')
    lm = instance.model.text_model.model
    lm.config.use_cache = lm.generation_config.use_cache = False
    lm.gradient_checkpointing_disable()
    spec = registry.MODELS[args.model]
    core = importlib.import_module(spec['package']+'.recurrent').install(lm)
    if spec['lora']:
        importlib.import_module(spec['package']+'.lora').install(core)
    architecture = audit_architecture(lm, args.model)
    encoder = audit_encoder(instance.model, args.model)
    before = training.identity(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model)
    if saved['contract']['initialization'] != initial:
        raise ValueError('published bytes/SHA differs from recorded training initialization')
    restored.update(restore_state(instance.model, saved, args.model), published_initialization_verified=True,
                    initial_checkpoint_sha256=initial['sha256'])
    registry.validate_restored(restored, args.model)
    del saved
    if training.identity(args.checkpoint) != before:
        raise ValueError('target checkpoint changed while loading/hashing')
    audit_architecture(lm, args.model)
    instance.device, instance.dtype, instance.max_new_tokens = torch.device(device), torch.float32, 100
    instance._mesh_t12_eval_model = args.model
    instance._mesh_t12_encoder_sha256 = encoder_identity(instance.model)
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device)
        torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('entire inference model must be frozen/eval/FP32, including learned Whisper block3')
    core.audit_mode = False
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=before['sha256'], checkpoint_bytes=before['bytes'],
        initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=initial['sha256'], s2_restore=restored,
        source_dtypes=['torch.float32'], state_entries=restored['state_entries'], text_config=lm.config.to_dict(),
        physical_layers=32, logical_layers=47, parameter_count=sum(p.numel() for p in instance.model.parameters()),
        architecture=architecture, encoder=encoder, encoder_weight_sha256=instance._mesh_t12_encoder_sha256,
        implementation='isolated_schema510_509_original_order_FP32_full_prefix_greedy',
        execution=dict(model=args.model, checkpoint_step=4264, schedule=list(spec['schedule']), use_cache=False,
                       cache_slots=0, memory_slots=5, audio_encoding='one_batch_per_question', memory_reset='per_full_forward'))
    return instance, audit


def validate_prefix(instance, prefix, mask, budget=100):
    import torch
    lm = instance.model.text_model.model
    if (prefix.ndim != 3 or prefix.shape[0] != 1 or prefix.dtype != torch.float32 or not bool(torch.isfinite(prefix).all())
            or mask.shape != prefix.shape[:2] or not bool(((mask == 0) | (mask == 1)).all())
            or not bool(mask[:, -1].all()) or not bool(mask.bool().any(-1).all())
            or prefix.shape[1]+budget > lm.config.max_position_embeddings or lm.config.use_cache or lm.model.gradient_checkpointing):
        raise ValueError('invalid FP32 batch1 full prefix/mask/context/no-cache policy; no truncation')


def greedy_full_prefix(instance, prefix, mask, max_new_tokens=100):
    import torch
    validate_prefix(instance, prefix, mask, max_new_tokens)
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 100:
        raise ValueError('generation budget must be1..100')
    hidden, whole_mask, ids = prefix, mask, []
    lm = instance.model.text_model.model
    for _ in range(max_new_tokens):
        out = lm(inputs_embeds=hidden, attention_mask=whole_mask, use_cache=False)
        logits = out.logits[:, -1]
        if logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()) or out.past_key_values is not None:
            raise ValueError('invalid FP32 finite/no-cache logits')
        token = logits.argmax(-1)
        ids.append(int(token[0]))
        if ids[-1] == 0:
            break
        hidden = torch.cat((hidden, instance.model.text_model.get_embeddings_from_tokens(token[:, None])), 1)
        whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
    return ids


def reference_logits(instance, prefix, mask):
    """Independent list-slot equations; effective W+2BA only on second Core pass."""
    import torch
    from torch.func import functional_call
    from transformers.models.llama.modeling_llama import create_causal_mask
    lm = instance.model.text_model.model
    core = lm.model
    spec = registry.MODELS[instance._mesh_t12_eval_model]
    positions = torch.arange(prefix.shape[1], device=prefix.device)
    pos = positions[None]
    causal = create_causal_mask(config=core.config, input_embeds=prefix, attention_mask=mask,
        cache_position=positions, past_key_values=None, position_ids=pos)
    rope = core.rotary_emb(prefix, pos)
    valid = mask[:, :, None].to(prefix.dtype)
    hidden = prefix*valid
    def block(value, i, loop=None):
        layer = core.layers[i]
        kw = dict(attention_mask=causal, position_ids=pos, past_key_value=None, cache_position=positions, position_embeddings=rope)
        replacements = {}
        if spec['lora'] and 13 <= i < 28:
            for name in spec['lora']['targets']:
                module = layer.get_submodule(name)
                if module.active:
                    raise ValueError('independent effective-weight reference requires adapters inactive')
                if loop == 1:
                    replacements[name+'.weight'] = module.weight+2.*(module.lora_B@module.lora_A)
        return (functional_call(layer, replacements, (value,), kw) if replacements else layer(value, **kw))*valid
    slots = [hidden, *[torch.zeros_like(hidden) for _ in range(4)]]
    def exchange(write, read, query, value):
        w = torch.softmax(core.routers[write](query).float(), -1)
        for s in range(5):
            slots[s] = slots[s]+w[:, :, s:s+1]*value
        r = torch.softmax(core.routers[read](query).float(), -1)
        return torch.stack([r[:, :, s:s+1]*slots[s] for s in range(5)], 1).sum(1)*valid
    for i in range(13):
        hidden = block(hidden, i)
    hidden = exchange('write_pre', 'read_pre', hidden, hidden)
    for loop in range(2):
        entry = hidden
        for i in range(13, 28):
            hidden = block(hidden, i, loop)
        hidden = exchange(f'write_{loop}', 'read_0' if loop == 0 else 'read_final', entry, hidden)
    for i in range(28, 32):
        hidden = block(hidden, i)
    return lm.lm_head((core.norm(hidden)*valid)[:, -1])


def full_prefix_reference(instance, prefix, mask):
    import torch
    validate_prefix(instance, prefix, mask)
    hidden, whole_mask, error, ids = prefix, mask, 0., []
    for _ in range(3):
        actual = instance.model.text_model.model(inputs_embeds=hidden, attention_mask=whole_mask, use_cache=False).logits[:, -1]
        expected = reference_logits(instance, hidden, whole_mask)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
            raise ValueError('independent full-prefix reference greedy token differs')
        error = max(error, float((actual-expected).abs().max()))
        token = actual.argmax(-1)
        ids.append(int(token[0]))
        hidden = torch.cat((hidden, instance.model.text_model.get_embeddings_from_tokens(token[:, None])), 1)
        whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
    return dict(status='PASS', steps=3, reference='explicit47_list_slots_effective_W_plus_2BA_second_Core_only',
                rtol=1e-4, atol=1e-4, max_abs_logit_error=error, argmax_equal=True, probe_ids=ids, use_cache=False)


def generate(instance, paths, prompt, *, observers=True, verify_reference=False, sample=None):
    import torch
    lm = instance.model.text_model.model
    core = lm.model
    model = instance._mesh_t12_eval_model
    spec = registry.MODELS[model]
    count = len(paths)
    if not 1 <= count <= 3:
        raise ValueError('expected1..3 original ordered audio clips')
    normalized = instance._normalise_prompt(prompt)+' answer: '
    prompt_ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
    captured, handles = {}, []
    metadata = dict(audio=[], audio_count=count, audio_backend=dict(audio.BACKEND), checked_forwards=0,
                    audio_encoder_calls=0, raw_encoder_calls=0, projector_calls=0, logical_layers=47, cache_slots=0, use_cache=False)
    had, previous = 'generate' in lm.__dict__, lm.__dict__.get('generate')
    def mono(_m, values):
        metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]), resampled_samples=int(values[0].shape[-1])))
    def crop(_m, _v, out):
        metadata['audio'][-1]['processed_waveform'] = tensor_fingerprint(out[0])
    def features(_m, _v, out):
        metadata['audio'][-1]['features'] = {k: tensor_fingerprint(v) for k, v in out.items()}
    def raw_encoder(_m, _v, out):
        metadata['raw_encoder_calls'] += 1
        if metadata['raw_encoder_calls'] != 1 or out[0].shape != (count, 1500, 384) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('one finite original batched Whisper raw1500 output required')
        captured['raw_whisper_output'] = tensor_fingerprint(out[0])
    def encoder(_m, _v, out):
        metadata['audio_encoder_calls'] += 1
        if metadata['audio_encoder_calls'] != 1 or out[0].shape != (count, 50, 384) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('one finite original batched native50 audio output required')
        captured['native50_output'] = tensor_fingerprint(out[0])
    def projector(_m, _v, out):
        metadata['projector_calls'] += 1
        if metadata['projector_calls'] != 1 or out[0].shape != (count, 50, lm.config.hidden_size) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('one finite original batched P1 projection required')
        captured['projector_output'] = tensor_fingerprint(out[0])
    def capture(**kw):
        allowed = {'inputs_embeds', 'attention_mask', 'max_new_tokens', 'do_sample', 'num_beams', 'early_stopping', 'no_repeat_ngram_size'}
        if (set(kw)-allowed or kw.get('max_new_tokens') != 100 or kw.get('do_sample') is not False
                or kw.get('num_beams') != 1 or kw.get('no_repeat_ngram_size') != 0 or kw.get('early_stopping') is not False):
            raise ValueError('public native greedy/max100 generation settings changed')
        prefix, mask = kw['inputs_embeds'], kw['attention_mask']
        validate_prefix(instance, prefix, mask)
        if prefix.shape[1] != 1+51*count+len(prompt_ids):
            raise ValueError('native multi-audio SEP/prompt prefix length differs')
        captured.update(prefix=tensor_fingerprint(prefix), prefix_attention_mask=mask[0].cpu().tolist())
        if verify_reference:
            captured['full_prefix_reference'] = full_prefix_reference(instance, prefix, mask)
        trace, norms, routers, active, generation_handles = [], [], [], [], []
        def begin(_m, _v, keys):
            trace.clear(); norms.clear(); routers.clear(); active.clear()
            if (keys.get('use_cache') is not False or keys.get('past_key_values') is not None
                    or keys['inputs_embeds'].shape[1] != prefix.shape[1]+metadata['checked_forwards']):
                raise ValueError('whole prefix must be recomputed without KV/hidden-state reuse')
        def finish(_m, _v, out):
            if (trace != list(spec['schedule']) or norms != [1] or routers != list(registry.ROUTERS)
                    or active != ([False]*105+[True]*105 if spec['lora'] else [])
                    or out.past_key_values is not None or out.logits.dtype != torch.float32 or not bool(torch.isfinite(out.logits[:, -1]).all())):
                raise ValueError('layer/router/finalnorm/Loop2-only LoRA/no-cache inference trajectory differs')
            if spec['lora']:
                importlib.import_module(spec['package']+'.lora').validate(core)
            metadata['checked_forwards'] += 1
        try:
            if observers:
                generation_handles = [lm.register_forward_pre_hook(begin, with_kwargs=True), lm.register_forward_hook(finish),
                                      core.norm.register_forward_hook(lambda *_: norms.append(1))]
                for i, layer in enumerate(core.layers):
                    generation_handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i)))
                for name, router in core.routers.items():
                    generation_handles.append(router.register_forward_pre_hook(lambda _m, _v, n=name: routers.append(n)))
                if spec['lora']:
                    for i in range(13, 28):
                        for name in spec['lora']['targets']:
                            generation_handles.append(core.layers[i].get_submodule(name).register_forward_pre_hook(lambda m, _v: active.append(m.active)))
            ids = greedy_full_prefix(instance, prefix, mask)
            captured['generated_token_ids'] = ids
            return torch.tensor([ids], dtype=torch.long, device=prefix.device)
        finally:
            for handle in generation_handles:
                handle.remove()
    started = time.monotonic()
    lm.generate = capture
    try:
        handles = [instance.model.audio_encoder.encoder.register_forward_hook(raw_encoder),
                   instance.model.audio_encoder.register_forward_hook(encoder),
                   instance.model.projector.register_forward_hook(projector)]
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono), instance.crop_or_pad.register_forward_hook(crop),
                        instance.feature_extractor.register_forward_hook(features)]
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            text = instance(audio=paths, prompt=prompt)
    finally:
        if had:
            lm.generate = previous
        else:
            del lm.generate
        for handle in handles:
            handle.remove()
    ids = captured['generated_token_ids']
    mapped = [instance.model.text_model.tokens_map[i] for i in ids]
    decoded = instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=True)
    if decoded.strip() != text or not 1 <= len(ids) <= 100 or (0 in ids and ids.index(0) != len(ids)-1):
        raise ValueError('native decode/max100/EOS differs')
    if observers and metadata['checked_forwards'] != len(ids):
        raise ValueError('LM forward count differs')
    captured.update(generated_original_token_ids=mapped, generated_text=text, generated_text_before_strip=decoded,
        generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=False),
        prompt_normalized=normalized, prompt_token_ids=prompt_ids, stop_reason='eos_token' if ids[-1] == 0 else 'max_new_tokens',
        generation_seconds=time.monotonic()-started, model_variant=model, checkpoint_step=4264,
        model_policy_sha256=registry.policy_sha(model), encoder_weight_sha256=instance._mesh_t12_encoder_sha256,
        lora_trace=dict(off=105, on=105, restored_inactive=True) if spec['lora'] and observers else None, **metadata)
    return captured


def audit_inputs(instance, args, catalog):
    from .data import AdmissionError
    lengths, fingerprints, errors = [], [], []
    context = instance.model.text_model.model.config.max_position_embeddings
    for row in catalog:
        try:
            normalized = instance._normalise_prompt(row['prompt'])+' answer: '
            ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
            count = len(row.get('audio_paths', [None]))
            length = 1+51*count+len(ids)
            if not 1 <= count <= 3 or not ids or 0 in ids or length+100 > context:
                raise ValueError('invalid audio/prompt or prompt+100 exceeds context; no truncation')
            lengths.append(length)
            fingerprints.append(dict(id=row['id'], prompt_normalized=normalized, prompt_token_ids=ids))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1, id=row['id'], error=str(exc)))
    if errors:
        raise AdmissionError('native_text', errors)
    if len(lengths) != registry.ROWS[args.benchmark]:
        raise ValueError('complete benchmark native prompts required')
    return dict(status='PASS', rows=len(catalog), prompt_width_min=min(lengths), prompt_width_max=max(lengths),
        native_prompt_sha256=common.sha(fingerprints), option_mask_sha256=common.sha(None), gold_used=False,
        truncation=False, question_options_split=False, context_limit=context, max_new_tokens=100)


def bind_gpu_environment():
    import os
    if not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('GPU_DEVICE_ORDINAL'):
        os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_DEVICE_ORDINAL']


def validate_gpu():
    import os
    import torch
    info = dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), gpu_device_ordinal=os.environ.get('GPU_DEVICE_ORDINAL'),
        nvidia_visible_devices=os.environ.get('NVIDIA_VISIBLE_DEVICES'), cuda_available=torch.cuda.is_available(),
        device_count=torch.cuda.device_count(), cuda_build=torch.version.cuda)
    if not info['cuda_available'] or info['device_count'] != 1:
        raise RuntimeError('single allocated GPU required: '+repr(info))
    torch.cuda.set_device(0)
    return dict(info, device='cuda:0')
