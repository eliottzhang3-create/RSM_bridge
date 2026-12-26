"""Exact complete-model restore; no optimizer, training dataset or RNG construction."""
import copy
import importlib
import re
from samsone_stage1 import common
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_eval import runtime as native
from . import registry, source


def training_modules(model):
    name = registry.MODELS[model]['package']
    return importlib.import_module(name+'.contract'), importlib.import_module(name+'.model')


def checkpoint_contract(saved, model):
    training, _ = training_modules(model)
    spec, expected = registry.MODELS[model], registry.CONTRACTS[model]
    if not isinstance(saved, dict) or not isinstance(saved.get('contract'), dict): raise ValueError('complete checkpoint contract required')
    c = saved['contract']
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route'] or saved.get('stage') != spec['stage']
            or type(saved.get('total_step')) is not int or saved['total_step'] != 4264 or saved.get('cursor') != [2, 0]
            or saved.get('epochs') != 2 or saved.get('text_epochs') != [1, 2] or saved.get('precision') != 'float32'
            or saved.get('autocast') is not False or saved.get('grad_scaler', 'missing') is not None
            or c.get('recipe') != expected['recipe'] or training.RECIPE != expected['recipe']
            or c.get('geometry') != expected['geometry'] or c.get('code') != expected['training_code'] or c.get('context_limit') != 8192
            or saved.get('scheduler') != expected['scheduler'] or saved.get('contract_sha256') != training.digest(c)
            or not re.fullmatch('[0-9a-f]{64}', str(c.get('dataset_seal')))
            or any(k in c for k in ('base_initialization', 'continuation')) or 'training_phase' in saved):
        raise ValueError('exact schema521/511 two-epoch final4264 producer/code/geometry/scheduler required; no Joint4 phase')
    extra = {}
    if model == registry.L5:
        registry.validate_receipt(saved.get('preparation_receipt'))
        if saved.get('progress') != dict(training_stage='formal', stage_step=4264, physical_updates=4478):
            raise ValueError('formal4264 after own214 requires physical4478 progress')
        extra = dict(progress=saved['progress'], preparation_receipt=saved['preparation_receipt'])
    elif any(k in saved for k in ('progress', 'preparation_receipt')):
        raise ValueError('T3 has source504 lineage, not own214 progress/receipt')
    return dict(status='REGISTERED_TWO_EPOCH_CHECKPOINT_PASS', route=spec['route'], schema_version=spec['schema'], stage=spec['stage'],
        step=4264, cursor=[2, 0], geometry=c['geometry'], scheduler_recorded=saved['scheduler'],
        training_contract_sha_recorded=saved['contract_sha256'], training_code_recorded=c['code'], training_dataset_seal_recorded=c['dataset_seal'],
        **registry.source_fields(model, c.get('initialization')), **registry.training_fields(model, c['recipe']), **extra,
        training_dataset_checked=False, stage1_checkpoint_loaded=False, optimizer_restored=False, scheduler_restored=False,
        rng_restored=False, training_cursor_restored=False)


def audit_architecture(lm, model):
    import torch
    from transformers import __version__
    s = registry.MODELS[model]; core = lm.model
    c, _ = training_modules(model)
    implementation = importlib.import_module(s['package']+'.recurrent')
    if (__version__ != '4.54.1' or type(core) is not implementation.MeshDecoder or len(core.layers) != 32
            or len({id(m) for m in core.layers}) != 32 or tuple(core.routers) != registry.ROUTERS
            or tuple(c.TRACE) != s['schedule'] or (c.CORE_START, c.CORE_STOP) != s['core']
            or c.RECIPE != registry.CONTRACTS[model]['recipe']
            or set(dict(core.named_children())) != {'embed_tokens', 'layers', 'norm', 'rotary_emb', 'routers', 'repool'}
            or core._parameters or core._buffers
            or any(tuple(r.weight.shape) != (5, lm.config.hidden_size) or tuple(r.bias.shape) != (5,) for r in core.routers.values())):
        raise ValueError('exact model-specific shared Core range/trace/MeSH inventory required')
    from .repool import audit
    count = sum(p.numel() for p in core.routers.parameters())+audit(core.repool, lm.config.hidden_size, model)
    if s['lora']:
        lora = importlib.import_module(s['package']+'.lora')
        count += lora.validate(core)
        if sum(isinstance(m, lora.Loop2Linear) for m in core.modules()) != 105 or c.LORA != s['lora']:
            raise ValueError('exact105 second-pass-only r8 adapter modules required')
    else:
        for layer in core.layers:
            for name in registry.MODELS[registry.T3]['lora']['targets']:
                if type(layer.get_submodule(name)) is not torch.nn.Linear: raise ValueError('L5 requires native projections without LoRA')
    if lm.config.hidden_size == 960 and count != s['added_parameters']: raise ValueError('production added parameter count differs')
    return dict(physical_layers=32, logical_layers=len(s['schedule']), core=list(s['core']), loops=2, memory_slots=5,
                router_count=6, added_parameters=count, lora_modules=105 if s['lora'] else 0)


def restore_state(audio_lm, saved, model):
    import torch
    audit_architecture(audio_lm.text_model.model, model)
    from .repool import audit as repool_audit
    repool_audit(audio_lm.text_model.model.model.repool, audio_lm.text_model.model.config.hidden_size, model, audio_lm.projector)
    training, implementation = training_modules(model)
    state = saved.get('state_dict')
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* state required')
    stripped = {n.removeprefix('audio_lm.'): v for n, v in state.items()}
    current = audio_lm.state_dict()
    if set(stripped) != set(current): raise ValueError('complete model state inventory differs')
    frozen = {}
    for n, v in stripped.items():
        expected = current[n]
        if (not torch.is_tensor(v) or v.shape != expected.shape or v.dtype != expected.dtype
                or v.is_floating_point() and v.dtype != torch.float32 or not bool(torch.isfinite(v).all())):
            raise ValueError('model tensor shape/FP32/finite differs: '+n)
        if not implementation.trainable_name('audio_lm.'+n):
            if not torch.equal(v, expected): raise ValueError('frozen initialization changed: '+n)
            frozen['audio_lm.'+n] = tensor_fingerprint(v)
    if training.digest(frozen) != saved.get('frozen_sha256'): raise ValueError('frozen state digest differs')
    groups = {role: [] for role in training.PEAKS}
    for n, p in audio_lm.named_parameters():
        full = 'audio_lm.'+n
        if implementation.trainable_name(full):
            groups[implementation.parameter_role(full, p)].append(dict(name=full, shape=list(p.shape), dtype=str(p.dtype)))
    if saved.get('optimizer_inventory') != list(groups.values()): raise ValueError('named training inventory differs')
    aliases = ['text_model.'+n for n in ('model.model.embed_tokens.weight', 'model.lm_head.weight', 'embedding_layer.weight')]
    if not all(torch.equal(stripped[aliases[0]], stripped[n]) for n in aliases): raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped, strict=True)
    if any(not torch.equal(v, stripped[n]) for n, v in audio_lm.state_dict().items()): raise ValueError('loaded model values differ')
    lm = audio_lm.text_model.model
    if not (audio_lm.text_model.embedding_layer.weight is lm.lm_head.weight is lm.get_input_embeddings().weight):
        raise ValueError('embedding/head tie lost')
    return dict(state_entries=len(stripped), strict_load=True, loaded_values_exact=True, named_parameter_inventory_verified=True,
        named_groups=len(groups), frozen_original_state_verified=True, frozen_sha256=saved['frozen_sha256'], tied_weights=True,
        trained_routers_loaded=True, optimizer_created=False)


def encoder_identity(audio_lm):
    return common.sha({n: tensor_fingerprint(v) for n, v in audio_lm.audio_encoder.state_dict().items()})


def construct(args, device='cpu', dtype='float32'):
    import torch
    if dtype != 'float32': raise ValueError('FP32 required')
    training, _ = training_modules(args.model)
    spec = registry.MODELS[args.model]
    before = training.identity(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model)
    admission = source.verify(args, saved)
    baseline = copy.copy(args); baseline.checkpoint = args.initial_checkpoint
    initial = training.identity(args.initial_checkpoint)
    if initial != saved['contract']['initialization']: raise ValueError('initialization changed from target recorded identity')
    if args.model == registry.L5:
        instance, audit = native.construct(baseline, device='cpu', dtype='float32')
        if audit['checkpoint_sha256'] != initial['sha256']: raise ValueError('published construction identity differs')
        importlib.import_module(spec['package']+'.recurrent').install(instance.model.text_model.model, instance.model.projector)
    else:
        constructor = importlib.import_module(spec['package']+'.initialization')
        instance, audit = constructor.construct(baseline, device='cpu', dtype='float32')
        if (audit.get('source_identity') != initial or audit.get('source_schema') != 504 or audit.get('source_step') != 214
                or audit.get('all_source_model_values_inherited') is not True or audit.get('lora_initialized') is not True
                or any(audit.get(k) is not False for k in ('optimizer_loaded', 'scheduler_loaded', 'rng_loaded', 'cursor_loaded'))):
            raise ValueError('T3 constructor must inherit original504 plus new V2-A/LoRA inventory only')
    lm = instance.model.text_model.model
    lm.config.use_cache = lm.generation_config.use_cache = False
    lm.gradient_checkpointing_disable()
    architecture = audit_architecture(lm, args.model)
    from .repool import audit as repool_audit
    repool_audit(lm.model.repool, lm.config.hidden_size, args.model, instance.model.projector)
    restored.update(restore_state(instance.model, saved, args.model), source_admission=admission,
                    target_only_for_inference=True, initial_checkpoint_sha256=initial['sha256'])
    registry.validate_restored(restored, args.model)
    del saved
    if training.identity(args.checkpoint) != before or training.identity(args.initial_checkpoint) != initial:
        raise ValueError('checkpoint changed during construction/restore')
    if args.model == registry.L5 and training.identity(args.preparation_checkpoint) != admission['source_identity']:
        raise ValueError('own preparation changed during construction/restore')
    audit_architecture(lm, args.model)
    repool_audit(lm.model.repool, lm.config.hidden_size, args.model, instance.model.projector)
    instance.device, instance.dtype, instance.max_new_tokens = torch.device(device), torch.float32, 100
    instance._v2a_l5_t3_eval_model = args.model
    instance._encoder_weight_sha256 = encoder_identity(instance.model)
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available(): raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device); torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('entire inference model must be frozen/eval/FP32')
    lm.model.audit_mode = False
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=before['sha256'], checkpoint_bytes=before['bytes'],
        initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=initial['sha256'], s2_restore=restored,
        source_dtypes=['torch.float32'], state_entries=restored['state_entries'], text_config=lm.config.to_dict(),
        physical_layers=32, logical_layers=len(spec['schedule']), architecture=architecture,
        encoder_weight_sha256=instance._encoder_weight_sha256, parameter_count=sum(p.numel() for p in instance.model.parameters()),
        implementation='isolated_schema521_511_V2A_full_prefix_FP32', execution=dict(model=args.model, checkpoint_step=4264,
            schedule=list(spec['schedule']), use_cache=False, cache_slots=0, memory_slots=5, memory_reset='per_full_forward', audio_encoding='one_batch_per_question'))
    return instance, audit
