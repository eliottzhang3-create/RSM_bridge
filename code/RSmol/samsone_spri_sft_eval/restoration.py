"""Strict schema471/472 final SFT model-only restoration; historical assets are provenance."""
import copy
import importlib
from samsone_stage1 import common
from samsone_stage1 import runtime as native
from samsone_stage1.runtime import tensor_fingerprint
from . import registry


def training_modules(model):
    package = registry.MODELS[model]['package']
    return importlib.import_module(package+'.contract'), importlib.import_module(package+'.model')


def checkpoint_contract(saved, model, step=registry.STEP):
    if model not in registry.MODELS or step != registry.STEP or not isinstance(saved,dict):
        raise ValueError('unregistered SFT evaluation checkpoint')
    spec = registry.MODELS[model]
    training,_ = training_modules(model)
    c = saved.get('contract',{})
    if not isinstance(c,dict) or not isinstance(c.get('geometry'),dict):
        raise ValueError('source SFT training geometry missing')
    g = training.geometry(c['geometry'].get('rows'))
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or type(saved.get('total_step')) is not int or saved['total_step'] != step
            or saved.get('cursor') != [2,0] or saved.get('epochs') != 2 or saved.get('stage') != spec['stage']
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler','missing') is not None or c.get('recipe') != training.RECIPE
            or c['geometry'] != g or g['total_steps'] != step
            or saved.get('scheduler') != {'completed_updates':step,'next_lrs':training.lrs_at(step,g)}
            or c.get('execution',{}).get('kind','formal') != 'formal'
            or saved.get('contract_sha256') != training.digest(c)
            or type(c.get('context_limit')) is not int or c['context_limit'] <= 52):
        raise ValueError(f"requires {model} {spec['stage']} schema{spec['schema']} final4264/cursor[2,0]/2epochs FP32 recipe")
    return dict(model=model,route=spec['route'],schema_version=spec['schema'],stage=spec['stage'],step=step,
        cursor=[2,0],geometry=g,training_data_format=c['recipe']['training_data_format'],
        training_code_recorded=c.get('code'),training_contract_sha_recorded=saved['contract_sha256'],
        training_dataset_seal_recorded=c.get('dataset_seal'),sft_parent_recorded=c.get('initialization'),
        training_sha_gate=False,training_dataset_checked=False,optimizer_restored=False,rng_restored=False,
        inference_rescaling=False,training_loss_executed=False,learned_loop_adapters_restored=model=='loop')


def restore_state(audio_lm, saved, model):
    import torch
    training,roles = training_modules(model)
    state = saved.get('state_dict')
    if not isinstance(state,dict) or not state or not all(k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* SFT state required')
    stripped = {k.removeprefix('audio_lm.'):v for k,v in state.items()}
    current = audio_lm.state_dict()
    if set(stripped) != set(current): raise ValueError('SFT complete model inventory differs')
    frozen = {}
    for name,value in stripped.items():
        target = current[name]
        if (not torch.is_tensor(value) or value.shape != target.shape or value.dtype != target.dtype
                or value.is_floating_point() and value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise ValueError('invalid SFT model tensor: '+name)
        if not roles.trainable_name('audio_lm.'+name):
            if not torch.equal(value,target): raise ValueError('frozen released value changed: '+name)
            frozen['audio_lm.'+name] = tensor_fingerprint(value)
    if saved.get('frozen_sha256') != training.digest(frozen): raise ValueError('SFT frozen checksum differs')
    groups = {role:[] for role in training.PEAKS}
    for name,param in audio_lm.named_parameters():
        name = 'audio_lm.'+name
        if roles.trainable_name(name):
            groups[roles.parameter_role(name,param)].append(dict(name=name,shape=list(param.shape),dtype=str(param.dtype)))
    if saved.get('optimizer_inventory') != list(groups.values()): raise ValueError('SFT named parameter inventory differs')
    aliases = ('text_model.model.model.embed_tokens.weight','text_model.model.lm_head.weight','text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]],stripped[key]) for key in aliases):
        raise ValueError('SFT tied embedding aliases disagree')
    audio_lm.load_state_dict(stripped,strict=True)
    if any(not torch.equal(value,stripped[name]) for name,value in audio_lm.state_dict().items()):
        raise ValueError('SFT model values differ after strict restoration')
    if audio_lm.text_model.embedding_layer.weight is not audio_lm.text_model.model.lm_head.weight:
        raise ValueError('embedding/head Parameter tie lost')
    return dict(state_entries=len(stripped),strict_load=True,loaded_values_exact=True,
        frozen_original_state_verified=True,frozen_sha256=saved['frozen_sha256'],tied_weights=True,
        named_parameter_inventory_verified=True,optimizer_created=False)


def construct(args, device='cpu', dtype='float32'):
    import torch
    from .moe import replace_ffns
    from .recurrent import install
    if dtype != 'float32': raise ValueError('SFT comparison requires FP32')
    spec = registry.MODELS[args.model]
    baseline = copy.copy(args); baseline.checkpoint = args.initial_checkpoint
    before_initial = args.initial_checkpoint.stat()
    instance,audit = native.construct(baseline,device='cpu',dtype='float32')
    initial_sha = audit['checkpoint_sha256']
    after_initial = args.initial_checkpoint.stat()
    if (before_initial.st_size,before_initial.st_mtime_ns) != (after_initial.st_size,after_initial.st_mtime_ns):
        raise ValueError('released checkpoint changed during construction')
    before = args.checkpoint.stat()
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    restored = checkpoint_contract(saved,args.model,args.step)
    if saved['contract'].get('released_initialization',{}).get('sha256') != initial_sha:
        raise ValueError('SFT original released initialization differs')
    replace_ffns(instance.model,initialize=False)
    if args.model == 'loop': install(instance.model)
    lm = instance.model.text_model.model
    if saved['contract']['context_limit'] != lm.config.max_position_embeddings:
        raise ValueError('SFT/native LM context differs')
    restored.update(restore_state(instance.model,saved,args.model))
    del saved
    sha = common.file_sha(args.checkpoint)
    after = args.checkpoint.stat()
    if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns):
        raise ValueError('SFT checkpoint changed during restoration/hashing')
    lm.config.use_cache = True; lm.generation_config.use_cache = True
    lm.gradient_checkpointing_disable()
    instance.device = torch.device(device); instance.dtype = torch.float32
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available(): raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device); torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device,dtype=torch.float32).eval().requires_grad_(False)
    for module in instance.model.modules():
        if isinstance(module,torch.nn.Dropout): module.p = 0.
    for layer in lm.model.layers: layer.self_attn.attention_dropout = 0.
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('complete model must be eval/frozen/FP32')
    audit.update(checkpoint=str(args.checkpoint),checkpoint_sha256=sha,initial_checkpoint=str(args.initial_checkpoint),
        initial_checkpoint_sha256=initial_sha,source_dtypes=['torch.float32'],destination_dtype='float32',s2_restore=restored,
        state_entries=restored['state_entries'],text_config=lm.config.to_dict(),
        parameter_count=sum(p.numel() for p in instance.model.parameters()),
        implementation='isolated_SPRI_SFT_model_only_restore',execution=dict(model=args.model,checkpoint_step=args.step,
            physical_layers=30,logical_layers=spec['slots'],cache_slots=spec['slots'],layer_trace=spec['trace'],
            moe_calls=spec['moe_calls'],moe_layers=list(range(6,26)),routed_experts=4,shared_experts=1,top_k=2,
            use_cache=True,inference_loss=False,svd_executed=False,new_parameters=0))
    return instance,audit
