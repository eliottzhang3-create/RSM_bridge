"""Strict Stage2 model-only restore and native frontend / no-cache greedy decoding."""
import copy
import importlib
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
    spec=registry.MODELS[model];record=registry.CONTRACTS[spec['variant']]
    if not isinstance(saved,dict) or not isinstance(saved.get('contract'),dict):raise ValueError('complete Joint4 checkpoint contract required')
    c=saved['contract'];g=c.get('geometry');step=spec['step']
    if (saved.get('schema_version')!=spec['schema'] or saved.get('route')!=spec['route'] or saved.get('stage')!=spec['stage']
            or type(saved.get('total_step')) is not int or saved['total_step']!=step
            or g!=record['geometry'] or g!=training.geometry(272824)
            or saved.get('cursor')!=list(training.cursor(step,g)) or saved.get('epochs')!=4 or saved.get('text_epochs')!=[1,2,3,4]
            or saved.get('training_phase')!=training.phase_state(step,g)
            or saved.get('scheduler')!={**training.phase_state(step,g),'next_lrs':training.lrs_at(step,g)}
            or saved.get('precision')!='float32' or saved.get('autocast') is not False or saved.get('grad_scaler','missing') is not None
            or c.get('recipe')!=training.RECIPE or c.get('code')!=record['training_code'] or c.get('context_limit')!=8192
            or saved.get('contract_sha256')!=training.digest(c)
            or 'base_initialization' in c or 'continuation' in c):
        raise ValueError('exact506/507 producer, four-epoch recipe/code, checkpoint step/cursor and phase scheduler required')
    import re
    if not re.fullmatch('[0-9a-f]{64}',str(c.get('dataset_seal'))):raise ValueError('sealed original S2 training dataset required')
    source=registry.source_fields(model,c.get('initialization'))
    if step==4264 and 'optimizer' in saved:
        opt=saved['optimizer']
        if (not isinstance(opt,dict) or opt.get('state')!={} or not isinstance(opt.get('param_groups'),list)
                or [r.get('role') for r in opt['param_groups']]!=list(training.PEAKS)
                or any(r.get('lr')!=1e-6 or r.get('phase_id')!=2 for r in opt['param_groups'])):
            raise ValueError('4264 boundary must contain phase2 fresh empty Adam metadata with nextLR1e-6')
    return dict(status='REGISTERED_JOINT4_CHECKPOINT_PASS',route=spec['route'],schema_version=spec['schema'],stage=spec['stage'],
        step=step,cursor=saved['cursor'],training_phase=saved['training_phase'],scheduler_recorded=saved['scheduler'],geometry=g,
        training_contract_sha_recorded=saved['contract_sha256'],training_code_recorded=c['code'],training_dataset_seal_recorded=c['dataset_seal'],
        **source,**registry.training_fields(model,c['recipe']),training_dataset_checked=False,
        stage1_checkpoint_loaded=False,optimizer_restored=False,scheduler_restored=False,rng_restored=False,training_cursor_restored=False)


def restore_state(audio_lm, saved, model):
    import torch
    audit_architecture(audio_lm.text_model.model,model)
    if registry.MODELS[model]['repool']:
        from .repool import audit as repool_audit
        repool_audit(audio_lm.text_model.model.model.repool,audio_lm.text_model.model.config.hidden_size,model,audio_lm.projector)
    training, implementation = training_modules(model)
    state = saved.get('state_dict')
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* model state required')
    stripped = {k.removeprefix('audio_lm.'): v for k, v in state.items()}
    current = audio_lm.state_dict()
    if set(stripped) != set(current):
        raise ValueError('complete model state inventory differs')
    frozen = {}
    for name, value in stripped.items():
        target = current[name]
        if (not torch.is_tensor(value) or value.shape != target.shape or value.dtype != target.dtype
                or value.is_floating_point() and value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise ValueError('model tensor shape/dtype/finite differs: '+name)
        if not implementation.trainable_name('audio_lm.'+name):
            if not torch.equal(value, target):
                raise ValueError('frozen published state changed: '+name)
            frozen['audio_lm.'+name] = tensor_fingerprint(value)
    if saved.get('frozen_sha256') != training.digest(frozen):
        raise ValueError('frozen state checksum differs')
    groups = {name: [] for name in training.PEAKS}
    for name, parameter in audio_lm.named_parameters():
        full = 'audio_lm.'+name
        if implementation.trainable_name(full):
            groups[implementation.parameter_role(full, parameter)].append(
                dict(name=full, shape=list(parameter.shape), dtype=str(parameter.dtype)))
    if saved.get('optimizer_inventory') != list(groups.values()):
        raise ValueError('named training parameter inventory differs')
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight',
               'text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]], stripped[n]) for n in aliases):
        raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped, strict=True)
    if any(not torch.equal(v, stripped[n]) for n, v in audio_lm.state_dict().items()):
        raise ValueError('loaded model values differ from target Stage2 state')
    lm = audio_lm.text_model.model
    if not (audio_lm.text_model.embedding_layer.weight is lm.lm_head.weight is lm.get_input_embeddings().weight):
        raise ValueError('embedding/head parameter tie lost')
    return dict(state_entries=len(stripped), strict_load=True, loaded_values_exact=True,
                named_parameter_inventory_verified=True, named_groups=len(groups),
                frozen_original_state_verified=True, frozen_sha256=saved['frozen_sha256'], tied_weights=True,
                trained_routers_loaded=registry.MODELS[model]['kind']=='mesh', optimizer_created=False)


def audit_architecture(lm, model):
    """Reject wrong decoder classes and slot inventories even if metadata is forged."""
    from transformers import __version__
    spec=registry.MODELS[model]
    core=lm.model
    if __version__!='4.54.1' or len(core.layers)!=32 or len({id(layer) for layer in core.layers})!=32:
        raise ValueError('registered native32 architecture/Transformers4.54.1 required')
    training,_=training_modules(model)
    registry.training_fields(model,training.RECIPE)
    if (tuple(training.TRACE)!=spec['schedule'] or training.RECIPE['loops']!=spec['loops']
            or training.RECIPE.get('choice_weight',0.)!=spec['choice_weight']):
        raise ValueError('registered training loop count/trace differs')
    if spec['kind']=='native':
        from transformers.models.llama.modeling_llama import LlamaModel
        if (type(core) is not LlamaModel or set(dict(core.named_children()))!={'embed_tokens','layers','norm','rotary_emb'}
                or core._parameters or core._buffers):
            raise ValueError('native32 requires exact original LlamaModel; no routers/memory/extra modules')
        return dict(kind='native',loops=1,logical_layers=32,memory_slots=0,router_count=0,added_parameters=0)
    module=importlib.import_module(spec['package']+'.recurrent')
    start,stop=spec['core']
    if (training.RECIPE.get('core_indices')!=list(range(start,stop))
            or (getattr(training,'CORE_START',start),getattr(training,'CORE_STOP',stop))!=(start,stop)):
        raise ValueError('registered exact Core bounds differ from training decoder')
    if type(core) is not module.MeshDecoder or tuple(core.routers)!=spec['routers']:
        raise ValueError('registered exact MeSH decoder/router inventory required')
    width=lm.config.hidden_size
    children={'embed_tokens','layers','norm','rotary_emb','routers'}
    if spec['output_projection']:children.add('final_read_output')
    if spec['acoustic']:children.add('acoustic')
    if spec['repool']:children.add('repool')
    if (set(dict(core.named_children()))!=children or core._parameters or core._buffers
            or any(tuple(r.weight.shape)!=(spec['slots'],width) or tuple(r.bias.shape)!=(spec['slots'],) for r in core.routers.values())):
        raise ValueError('MeSH slot shape or module inventory differs')
    added=sum(p.numel() for p in core.routers.parameters())
    if spec['acoustic']:
        from .acoustic import audit as acoustic_audit
        added+=acoustic_audit(core.acoustic,width)
    if spec['repool']:
        from .repool import audit as repool_audit
        # The native projector is supplied by construct/restore; shape audit
        # also works with the registered P2 class here.
        added+=repool_audit(core.repool,width,model)
    if spec['output_projection']:
        import torch
        projection=core.final_read_output
        if (type(projection) is not torch.nn.Linear or projection.bias is not None
                or tuple(projection.weight.shape)!=(spec['slots'],width)
                or training.OUTPUT_NORM_EPS!=spec['output_norm_eps']):
            raise ValueError('exact bias-free final-read U[slots,hidden] and non-affine RMS epsilon required')
        added+=projection.weight.numel()
    return dict(kind='mesh',loops=spec['loops'],logical_layers=len(spec['schedule']),memory_slots=spec['slots'],router_count=len(spec['routers']),
        final_read_output_projection=spec['output_projection'],added_parameters=added)


def construct(args, device='cpu', dtype='float32'):
    import torch
    if dtype != 'float32':
        raise ValueError('evaluation requires FP32')
    training, _ = training_modules(args.model)
    baseline = copy.copy(args)
    baseline.checkpoint = args.initial_checkpoint
    initial = training.identity(args.initial_checkpoint)
    if initial['sha256'] != registry.PUBLISHED_SHA256:
        raise ValueError('expected original published Samsone356M reference')
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    if training.identity(args.initial_checkpoint) != initial or audit['checkpoint_sha256'] != initial['sha256']:
        raise ValueError('published reference changed during construction')
    lm = instance.model.text_model.model
    lm.config.use_cache = False
    lm.generation_config.use_cache = False
    lm.gradient_checkpointing_disable()
    spec = registry.MODELS[args.model]
    if spec['kind']=='mesh':
        recurrent=importlib.import_module(spec['package']+'.recurrent')
        core=recurrent.install(lm,instance.model.projector) if spec['repool'] else recurrent.install(lm)
        if spec['output_projection']:
            # Inference constructs the COMPLETE target inventory first, then
            # strictly replaces it from the selected4264/8528 checkpoint. Never replay training
            # transfer or reset the learned U after this full-state restoration.
            recurrent.install_output_projection(core)
    architecture=audit_architecture(lm,args.model)
    if spec['repool']:
        from .repool import audit as repool_audit
        repool_audit(core.repool,lm.config.hidden_size,args.model,instance.model.projector)
    before = training.identity(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model)
    if saved['contract']['initialization']!=initial:raise ValueError('actual published identity differs from recorded initialization')
    restored.update(published_initialization_verified=True,initial_checkpoint_sha256=initial['sha256'])
    restored.update(restore_state(instance.model, saved, args.model))
    audit_architecture(lm,args.model)
    if spec['repool']:repool_audit(core.repool,lm.config.hidden_size,args.model,instance.model.projector)
    del saved
    if training.identity(args.checkpoint) != before:
        raise ValueError('target checkpoint changed while loading/hashing')
    instance.device = torch.device(device)
    instance.dtype = torch.float32
    instance.max_new_tokens = 100
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device)
        torch.cuda.manual_seed_all(registry.EVALUATION_SEED)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('entire inference model must be frozen/eval/FP32')
    if spec['kind']=='mesh':
        lm.model.audit_mode = False
    spec = registry.MODELS[args.model]
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=before['sha256'], checkpoint_bytes=before['bytes'],
                 initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=initial['sha256'],
                 s2_restore=restored, source_dtypes=['torch.float32'], state_entries=restored['state_entries'],
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(spec['schedule']),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 architecture=architecture,
                 implementation='isolated_schema506_507_four_checkpoints_original_order_eval1234_full_prefix_greedy',
                 execution=dict(model=args.model, checkpoint_step=spec['step'], schedule=list(spec['schedule']),
                                use_cache=False, cache_slots=0, memory_slots=spec['slots'],
                                audio_encoding='one_batch_per_question', memory_reset='per_full_forward' if spec['kind']=='mesh' else 'no_memory'))
    instance._joint4_v2bc_eval_model = args.model
    return instance, audit


def validate_prefix(instance, prefix, mask, budget=100):
    import torch
    lm = instance.model.text_model.model
    if (prefix.ndim != 3 or prefix.shape[0] != 1 or prefix.dtype != torch.float32
            or not bool(torch.isfinite(prefix).all()) or mask.shape != prefix.shape[:2]
            or not bool(((mask == 0) | (mask == 1)).all()) or not bool(mask[:, -1].all())
            or not bool(mask.bool().any(-1).all()) or prefix.shape[1]+budget > lm.config.max_position_embeddings
            or lm.config.use_cache or lm.model.gradient_checkpointing):
        raise ValueError('invalid FP32 batch1 full prefix/mask/context/no-cache policy; no truncation')


def forward_context(instance,context,length):
    spec=registry.MODELS[instance._joint4_v2bc_eval_model]
    if bool(spec['acoustic'] or spec['repool'])!=(context is not None):raise ValueError('explicit per-question branch context required for506/507')
    if spec['repool']:
        from .repool import extend
        return extend(context,length)
    from .acoustic import extend
    return extend(context,length)


def greedy_full_prefix(instance, prefix, mask, max_new_tokens=100, *, context=None):
    """No memory or KV survives a whole-prefix LM call; generated EOS is retained."""
    import torch
    validate_prefix(instance, prefix, mask, max_new_tokens)
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 100:
        raise ValueError('generation budget must be1..100')
    lm = instance.model.text_model.model
    hidden, whole_mask, ids = prefix, mask, []
    for _ in range(max_new_tokens):
        output = lm(inputs_embeds=hidden, attention_mask=whole_mask, use_cache=False,**forward_context(instance,context,hidden.shape[1]))
        logits = output.logits[:, -1]
        if logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()) or output.past_key_values is not None:
            raise ValueError('invalid FP32 finite/no-cache logits')
        token = logits.argmax(-1)
        ids.append(int(token[0]))
        if ids[-1] == 0:
            break
        hidden = torch.cat((hidden, instance.model.text_model.get_embeddings_from_tokens(token[:, None])), 1)
        whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
    return ids


def reference_logits(instance, prefix, mask, *, context=None):
    """Independent registered native32 or explicit MeSH list equations."""
    import torch
    from transformers.models.llama.modeling_llama import LlamaModel,create_causal_mask
    lm = instance.model.text_model.model
    core = lm.model
    spec=registry.MODELS[instance._joint4_v2bc_eval_model]
    if spec['kind']=='native':
        hidden=LlamaModel.forward(core,inputs_embeds=prefix,attention_mask=mask,use_cache=False).last_hidden_state
        return lm.lm_head(hidden[:,-1])
    positions = torch.arange(prefix.shape[1], device=prefix.device)
    pos = positions[None]
    causal = create_causal_mask(config=core.config, input_embeds=prefix, attention_mask=mask,
        cache_position=positions, past_key_values=None, position_ids=pos)
    rope = core.rotary_emb(prefix, pos)
    valid = mask[:, :, None].to(prefix.dtype)
    hidden = prefix*valid
    def block(value, i):
        return core.layers[i](value, attention_mask=causal, position_ids=pos, past_key_value=None,
            cache_position=positions, position_embeddings=rope)*valid
    if spec['kind']=='mesh':
        slots = [hidden, *[torch.zeros_like(hidden) for _ in range(spec['slots']-1)]]
        def exchange(write, read, query, value):
            w = torch.softmax(core.routers[write](query).float(), -1)
            for s in range(spec['slots']):
                slots[s] = slots[s]+w[:, :, s:s+1]*value
            logits=core.routers[read](query).float()
            if read=='read_final' and spec['output_projection']:
                normalized=value.float()*torch.rsqrt(value.float().square().mean(-1,keepdim=True)+spec['output_norm_eps'])
                logits=logits+torch.nn.functional.linear(normalized,core.final_read_output.weight)
            r = torch.softmax(logits, -1)
            return torch.stack([r[:, :, s:s+1]*slots[s] for s in range(spec['slots'])], 1).sum(1)*valid
        start,stop=spec['core']
        for i in range(start):
            hidden = block(hidden, i)
        hidden = exchange('write_pre', 'read_pre', hidden, hidden)
        for loop in range(spec['loops']):
            entry = hidden
            if spec['acoustic'] and loop==1:hidden=entry+delta
            if spec['repool'] and loop==1:
                from .repool import reference_delta
                hidden=entry+reference_delta(core.repool,first,entry,forward_context(instance,context,prefix.shape[1]),spec['variant'])
            for i in range(start, stop):
                hidden = block(hidden, i)
            if spec['acoustic'] and loop==0:
                from .acoustic import reference_delta
                inputs=forward_context(instance,context,prefix.shape[1])
                delta=reference_delta(core.acoustic,hidden,inputs['acoustic_features'],inputs['acoustic_mask'],inputs['option_mask'])
            if spec['repool'] and loop==0:first=hidden
            read = f'read_{loop}' if loop+1 < spec['loops'] else 'read_final'
            hidden = exchange(f'write_{loop}', read, entry, hidden)
        for i in range(stop, 32):
            hidden = block(hidden, i)
        hidden = core.norm(hidden)*valid
    return lm.lm_head(hidden[:, -1])


def full_prefix_reference(instance, prefix, mask, *, context=None):
    import torch
    validate_prefix(instance, prefix, mask)
    hidden, whole_mask, error, ids = prefix, mask, 0., []
    for _ in range(3):
        actual = instance.model.text_model.model(inputs_embeds=hidden, attention_mask=whole_mask, use_cache=False,**forward_context(instance,context,hidden.shape[1])).logits[:, -1]
        expected = reference_logits(instance, hidden, whole_mask,context=context)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        if not torch.equal(actual.argmax(-1), expected.argmax(-1)):
            raise ValueError('full-prefix/reference greedy token differs')
        error = max(error, float((actual-expected).abs().max()))
        token = actual.argmax(-1)
        ids.append(int(token[0]))
        hidden = torch.cat((hidden, instance.model.text_model.get_embeddings_from_tokens(token[:, None])), 1)
        whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
    spec=registry.MODELS[instance._joint4_v2bc_eval_model]
    return dict(status='PASS', steps=3, reference=(f"explicit_core_{spec['core'][0]}_{spec['core'][1]}_{spec['loops']}_loop_{spec['slots']}_slot_equations"+
        ('_with_learned_query_RMSNorm_fourhead_acoustic_retrieval' if spec['acoustic'] else '')+
        ('_with_dynamic_fusion_gate_independent_P2_'+spec['variant'] if spec['repool'] else '')+
        ('_with_output_conditioned_final_read' if spec['output_projection'] else '')) if spec['kind']=='mesh' else 'native_LlamaModel_no_cache',
                rtol=1e-4, atol=1e-4, max_abs_logit_error=error, argmax_equal=True, probe_ids=ids, use_cache=False)


def generate(instance, paths, prompt, *, observers=True, verify_reference=False, sample=None):
    """Retain public native preprocessing/prompt/decode; replace only its LM generator."""
    import torch
    lm = instance.model.text_model.model
    core = lm.model
    model = instance._joint4_v2bc_eval_model
    spec=registry.MODELS[model]
    expected = list(spec['schedule'])
    captured, handles = {}, []
    acoustic_context=None;valid_samples=[];raw_calls=[]
    branch=bool(spec['acoustic'] or spec['repool'])
    if branch:
        from . import query
        if sample is None or sample['prompt']!=prompt:raise ValueError('original structured sample required for506/507')
        from . import repool_query
        option_query=(repool_query if spec['repool'] else query).describe(instance,sample)
    clip_count = len(paths)
    if not 1 <= clip_count <= 3:
        raise ValueError('MMAU-Pro requires1..3 original ordered clips')
    normalized = instance._normalise_prompt(prompt)+' answer: '
    prompt_ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
    metadata = dict(model_variant=spec['variant'],checkpoint_step=spec['step'],branch_policy_sha256=common.sha(spec['repool']),audio=[], audio_count=clip_count, audio_backend=dict(audio.BACKEND), checked_forwards=0, audio_encoder_calls=0,
                    logical_layers=len(expected), cache_slots=0, use_cache=False)
    had = 'generate' in lm.__dict__
    previous = lm.__dict__.get('generate')
    def mono(_m, values):
        metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]), resampled_samples=int(values[0].shape[-1])))
    def crop(_m, _v, out):
        metadata['audio'][-1]['processed_waveform'] = tensor_fingerprint(out[0])
    def features(_m, _v, out):
        metadata['audio'][-1]['features'] = {k: tensor_fingerprint(v) for k, v in out.items()}
    def encoder(_m, _v, out):
        metadata['audio_encoder_calls'] += 1
        if metadata['audio_encoder_calls'] != 1 or out[0].shape != (clip_count, 50, 384) or not bool(torch.isfinite(out[0]).all()):
            raise ValueError('native ordered clips must be encoded once as finite[N,50,384]')
    def capture(**kw):
        allowed = {'inputs_embeds', 'attention_mask', 'max_new_tokens', 'do_sample', 'num_beams',
                   'early_stopping', 'no_repeat_ngram_size'}
        if (set(kw)-allowed or kw.get('max_new_tokens') != 100 or kw.get('do_sample') is not False
                or kw.get('num_beams') != 1 or kw.get('no_repeat_ngram_size') != 0 or kw.get('early_stopping') is not False):
            raise ValueError('public native greedy/max100 generation settings changed')
        nonlocal acoustic_context
        prefix, mask = kw['inputs_embeds'], kw['attention_mask']
        if branch:
            if len(raw_calls)!=1 or acoustic_context is None:raise ValueError('one raw Whisper call required before decode')
            if spec['repool']:
                from . import repool
                acoustic_context['query_regions']=repool.regions(option_query,prefix.shape[1],prefix.device)
            else:acoustic_context['option_mask']=acoustic.options(option_query,prefix.shape[1],prefix.device)
            captured.update(option_query=option_query)
        validate_prefix(instance, prefix, mask)
        if prefix.shape[1] != 1+51*clip_count+len(prompt_ids):
            raise ValueError('native multi-audio SEP/prompt prefix length differs')
        captured.update(prefix=tensor_fingerprint(prefix), prefix_attention_mask=mask[0].cpu().tolist())
        if verify_reference:
            captured['full_prefix_reference'] = full_prefix_reference(instance, prefix, mask,context=acoustic_context)
        trace, norms, routers, projections, acoustic_calls, generation_handles = [], [], [], [], [], []
        def begin(_m, _v, keys):
            trace.clear(); norms.clear(); routers.clear(); projections.clear(); acoustic_calls.clear()
            if keys.get('use_cache') is not False or keys.get('past_key_values') is not None:
                raise ValueError('full-prefix generation unexpectedly used KV cache')
            if keys['inputs_embeds'].shape[1] != prefix.shape[1]+metadata['checked_forwards']:
                raise ValueError('generation omitted original prefix or reused hidden states')
        def finish(_m, _v, out):
            expected_routers = list(spec['routers'])
            if (trace != expected or norms != [1] or routers != expected_routers or out.past_key_values is not None
                    or projections != ([1] if spec['output_projection'] else [])
                    or acoustic_calls != ([1] if branch else [])
                    or out.logits.dtype != torch.float32 or not bool(torch.isfinite(out.logits[:, -1]).all())):
                raise ValueError('invalid layer/router/final-norm/no-cache inference trajectory')
            metadata['checked_forwards'] += 1
        try:
            if observers:
                generation_handles = [lm.register_forward_pre_hook(begin, with_kwargs=True), lm.register_forward_hook(finish),
                    core.norm.register_forward_hook(lambda *_: norms.append(1))]
                for i, layer in enumerate(core.layers):
                    generation_handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i)))
                if spec['kind']=='mesh':
                    for name, router in core.routers.items():
                        generation_handles.append(router.register_forward_pre_hook(lambda _m, _v, n=name: routers.append(n)))
                    if spec['acoustic']:
                        generation_handles.append(core.acoustic.register_forward_hook(lambda *_:acoustic_calls.append(1)))
                    if spec['repool']:
                        generation_handles.append(core.repool.register_forward_hook(lambda *_:acoustic_calls.append(1)))
                    if spec['output_projection']:
                        generation_handles.append(core.final_read_output.register_forward_pre_hook(lambda *_:projections.append(1)))
            ids = greedy_full_prefix(instance, prefix, mask,context=acoustic_context)
            captured['generated_token_ids'] = ids
            return torch.tensor([ids], dtype=torch.long, device=prefix.device)
        finally:
            for handle in generation_handles:
                handle.remove()
    def effective_length(_m,_v,out):
        m=out[1]
        if m.shape!=(1,480000) or not bool(((m==0)|(m==1)).all()):raise ValueError('native waveform validity mask changed')
        valid_samples.append(int(m.sum()))
    def raw_encoder(_m,_v,out):
        nonlocal acoustic_context
        raw_calls.append(1)
        if len(raw_calls)!=1 or out[0].shape!=(clip_count,1500,384) or len(valid_samples)!=clip_count:
            raise ValueError('one original batched1500-frame Whisper output required')
        if spec['acoustic']:
            acoustic_context,description=acoustic.context(out[0],valid_samples)
            captured['acoustic_context']=dict(description,raw_encoder_calls=1)
        else:captured['raw']=out[0]
    def native_average(_m,_v,out):
        nonlocal acoustic_context
        from . import repool
        if 'raw' not in captured or not bool((out[1]==1).all()):raise ValueError('raw encoder/native50 ordering or native mask differs')
        acoustic_context,description=repool.context(captured.pop('raw'),valid_samples,out[0])
        captured['acoustic_context']=dict(description,raw_encoder_calls=1)
    started = time.monotonic()
    lm.generate = capture
    try:
        if branch:
            handles += [instance.crop_or_pad.register_forward_hook(effective_length),
                instance.model.audio_encoder.encoder.register_forward_hook(raw_encoder)]
        if spec['repool']:handles.append(instance.model.audio_encoder.pooler.register_forward_hook(native_average))
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono), instance.crop_or_pad.register_forward_hook(crop),
                       instance.feature_extractor.register_forward_hook(features), instance.model.audio_encoder.register_forward_hook(encoder)]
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
    if observers and (metadata['checked_forwards'] != len(ids) or metadata['audio_encoder_calls'] != 1):
        raise ValueError('audio/LM forward counts differ')
    captured.update(generated_original_token_ids=mapped, generated_text=text, generated_text_before_strip=decoded,
        generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=False),
        prompt_normalized=normalized, prompt_token_ids=prompt_ids,
        stop_reason='eos_token' if ids[-1] == 0 else 'max_new_tokens', generation_seconds=time.monotonic()-started, **metadata)
    return captured


def audit_inputs(instance, args, catalog):
    from .data import AdmissionError
    lengths, fingerprints, errors,queries = [], [], [], []
    context = instance.model.text_model.model.config.max_position_embeddings
    for row in catalog:
        try:
            normalized = instance._normalise_prompt(row['prompt'])+' answer: '
            ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
            clip_count = len(row.get('audio_paths',[None]))
            if not 1 <= clip_count <= 3:
                raise ValueError('expected1..3 ordered audio paths')
            length = 1+51*clip_count+len(ids)
            if not ids or 0 in ids or length+100 > context:
                raise ValueError('empty/EOS-containing prompt or prompt+100 exceeds context; no truncation')
            if registry.MODELS[args.model]['acoustic'] or registry.MODELS[args.model]['repool']:
                from . import query
                from . import repool_query
                queries.append((row['id'],(repool_query if registry.MODELS[args.model]['repool'] else query).describe(instance,row)))
            lengths.append(length)
            fingerprints.append(dict(id=row['id'], prompt_normalized=normalized, prompt_token_ids=ids))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1, id=row['id'], error=str(exc)))
    if errors:
        raise AdmissionError('native_text', errors)
    if len(lengths) != registry.ROWS[args.benchmark]:
        raise ValueError('complete benchmark native prompts required')
    return dict(status='PASS', rows=len(catalog), prompt_width_min=min(lengths), prompt_width_max=max(lengths),
                native_prompt_sha256=common.sha(fingerprints),
                option_mask_sha256=query.fingerprint(queries) if queries else common.sha(None), gold_used=False, truncation=False,
                question_options_split=False, context_limit=context, max_new_tokens=100)


def bind_gpu_environment():
    """Preserve container isolation; only adopt an explicit scheduler ordinal."""
    import os
    if not os.environ.get('CUDA_VISIBLE_DEVICES') and os.environ.get('GPU_DEVICE_ORDINAL'):
        os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['GPU_DEVICE_ORDINAL']


def validate_gpu():
    import os
    import torch
    info = dict(cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_device_ordinal=os.environ.get('GPU_DEVICE_ORDINAL'), nvidia_visible_devices=os.environ.get('NVIDIA_VISIBLE_DEVICES'),
        cuda_available=torch.cuda.is_available(), device_count=torch.cuda.device_count(), cuda_build=torch.version.cuda)
    if not info['cuda_available'] or info['device_count'] != 1:
        raise RuntimeError('single allocated GPU required: '+repr(info))
    torch.cuda.set_device(0)
    return dict(info, device='cuda:0')
