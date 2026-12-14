"""Strict schema103 model-only restore and original FP32 raw-T3 generation."""
import copy
import importlib
import time
from samsone_stage1 import common, audio
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import initialization as native
from . import registry


def checkpoint_contract(saved, model, step=12789):
    from mizar_s3_data_prepare.io_utils import digest
    spec = registry.MODELS[model]
    training = importlib.import_module(spec['package'] + '.contract')
    if step not in registry.STEPS:
        raise ValueError('unregistered checkpoint step')
    c = saved.get('contract', {})
    if not isinstance(c, dict):
        raise ValueError('training contract must be a mapping')
    geometry = c.get('geometry', {})
    if not isinstance(geometry, dict):
        raise ValueError('training geometry must be a mapping')
    expected_geometry = training.geometry(geometry.get('rows', 0))
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or type(saved.get('total_step')) is not int or saved['total_step'] != step
            or saved.get('cursor') != list(training.cursor(step, expected_geometry))
            or saved.get('cursor') != list(registry.STEPS[step]['cursor']) or saved.get('epochs') != 3
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler', 'missing') is not None
            or c.get('recipe') != training.RECIPE or geometry != expected_geometry
            or expected_geometry['total_steps'] != registry.TOTAL_STEPS
            or step not in expected_geometry['checkpoint_steps']
            or c.get('execution') != dict(kind='formal', smoke_updates=None)):
        raise ValueError(f'expected formal schema103 delta LogitNorm route/step{step}/cursor{registry.STEPS[step]["cursor"]}/3epoch FP32 recipe and actual-row geometry')
    if saved.get('contract_sha256') != digest(c):
        raise ValueError('saved training contract checksum differs from its recorded contents')
    if c.get('initialization', {}).get('sha256') != training.RELEASED_SHA256:
        raise ValueError('training initialization differs from the calibrated released checkpoint SHA256')
    return dict(route=saved['route'], schema_version=saved['schema_version'], step=saved['total_step'],
                cursor=saved['cursor'], geometry=c['geometry'], training_data_format=c['recipe']['training_data_format'],
                training_code_recorded=c.get('code'), training_contract_sha_recorded=saved['contract_sha256'],
                training_dataset_seal_recorded=c.get('dataset_seal'), training_sha_gate=False,
                training_dataset_checked=False, optimizer_restored=False, rng_restored=False, inference_rescaling=False,
                radius_used_in_forward=False, training_loss=c['recipe']['loss'],
                adapter_contract=c['recipe']['adapters'], formal_training=True)


def restore_state(audio_lm, saved, model):
    import torch
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import adapters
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
    # Check named training groups without constructing an optimizer or loading
    # its moments. Shared embedding/head is enumerated only once, as in training.
    training_model = importlib.import_module(registry.MODELS[model]['package'] + '.model')
    groups = {name: [] for name in importlib.import_module(registry.MODELS[model]['package'] + '.contract').LR_GROUPS}
    for name, param in audio_lm.named_parameters():
        full_name = 'audio_lm.' + name
        role = training_model.parameter_group(full_name)
        if role != 'frozen':
            groups[role].append(dict(name=full_name, shape=list(param.shape), dtype=str(param.dtype)))
    if saved.get('optimizer_inventory') != list(groups.values()):
        raise ValueError('named training parameter inventory differs')
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight',
               'text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]], stripped[n]) for n in aliases):
        raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped, strict=True)
    if any(not torch.equal(v, stripped[n]) for n, v in audio_lm.state_dict().items()):
        raise ValueError('restored model values differ')
    if audio_lm.text_model.embedding_layer.weight is not audio_lm.text_model.model.lm_head.weight:
        raise ValueError('native embedding/head Parameter tie lost')
    adapter_inventory = adapters.audit(audio_lm.text_model.model.model)
    return dict(state_entries=len(stripped), strict_load=True, loaded_values_exact=True,
                frozen_original_state_verified=True, frozen_sha256=saved['frozen_sha256'], tied_weights=True,
                trained_reentry_loaded=True, trained_lora_loaded=True, trained_step_biases_loaded=True,
                trained_sep_loaded=True,
                adapter_parameters=adapter_inventory, named_parameter_inventory_verified=True, optimizer_created=False)


def construct(args, device='cpu', dtype='float32'):
    import torch
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import adapters
    if dtype != 'float32':
        raise ValueError('comparable S2 evaluation requires FP32')
    baseline = copy.copy(args); baseline.checkpoint = args.initial_checkpoint
    initial_stat = args.initial_checkpoint.stat()
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.contract import RELEASED_SHA256
    initial_after = args.initial_checkpoint.stat()
    if ((initial_stat.st_size, initial_stat.st_mtime_ns) != (initial_after.st_size, initial_after.st_mtime_ns)
            or audit['checkpoint_sha256'] != RELEASED_SHA256):
        raise ValueError('original calibrated released checkpoint SHA256 differs or changed during load')
    lm = instance.model.text_model.model
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.recurrent import install
    lm.config.use_cache = False
    install(lm)
    before = args.checkpoint.stat()
    signature = (before.st_size, before.st_mtime_ns)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model, args.step)
    if saved['contract'].get('initialization', {}).get('sha256') != audit['checkpoint_sha256']:
        raise ValueError('training initialization differs from the supplied released Samsone356M checkpoint')
    restored.update(restore_state(instance.model, saved, args.model))
    del saved
    trained_sha = common.file_sha(args.checkpoint)
    after = args.checkpoint.stat()
    if signature != (after.st_size, after.st_mtime_ns):
        raise ValueError('checkpoint changed while loading/hashing')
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
                 state_entries=restored['state_entries'], implementation='isolated_Samsone356M_schema103_delta_LogitNorm_model_only_restore_raw_T3_native_generation',
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(schedule),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(model=args.model, checkpoint_step=args.step, schedule=list(schedule), use_cache=True, cache_slots=len(schedule)))
    audit['execution'].update(gate_calls=2, reentry_after_logical_blocks=[28,43], final_norm_calls=1)
    audit['execution'].update(lora_banks=['base_only','pass2','pass3'],
        step_biases=['pass2','pass3'], reentry_before_logical_blocks=[29,44],
        residual='previous_pass_input_U', delta='previous_Y_minus_matching_U',
        reentry_order='projection_then_RMSNorm_then_sigmoid_gate_then_residual_and_bias',
        first_pass='direct_core_output', coda='base_only', sep='trained_checkpoint_value')
    audit['adapter_parameters'] = adapters.audit(lm.model)
    audit['reentry_parameters'] = sum(p.numel() for p in lm.model.reentry.parameters())
    audit['execution'].update(readout='raw_T3', inference_rescaling=False, training_loss_executed=False)
    instance._s2_eval_model = args.model
    return instance, audit


def cache_reference(instance,prefix,mask):
    """Actual prefix plus two incremental steps vs unchanged training decoder."""
    import torch
    training=importlib.import_module(registry.MODELS[instance._s2_eval_model]['package']+'.recurrent')
    decoder=instance.model.text_model.model.model;lm=instance.model.text_model.model
    reference=copy.copy(decoder);reference.__class__=training.RecurrentDecoder
    reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
    whole=prefix;whole_mask=mask;past=None;max_error=0.;ids=[]
    try:
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):
            for step in range(3):
                inputs=prefix if step==0 else next_embed
                cached=decoder(inputs_embeds=inputs,attention_mask=whole_mask,past_key_values=past,use_cache=True)
                past=cached.past_key_values
                full=reference(inputs_embeds=whole,attention_mask=whole_mask,use_cache=False)
                cached_logits=lm.lm_head(cached.last_hidden_state[:,-1]);full_logits=lm.lm_head(full.last_hidden_state[:,-1])
                torch.testing.assert_close(cached_logits,full_logits,rtol=1e-4,atol=1e-4)
                if not torch.equal(cached_logits.argmax(-1),full_logits.argmax(-1)):raise ValueError('cache/reference greedy token differs')
                max_error=max(max_error,float((cached_logits-full_logits).abs().max()))
                # Test continuation even if the comparison token happens to be EOS.
                token=cached_logits.argmax(-1);ids.append(int(token.item()))
                next_embed=lm.get_input_embeddings()(token.unsqueeze(-1))
                whole=torch.cat((whole,next_embed),1)
                whole_mask=torch.cat((whole_mask,torch.ones_like(whole_mask[:,:1])),1)
        return dict(status='PASS',reference=training.__name__+'.RecurrentDecoder_no_cache',steps=3,
                    max_abs_logit_error=max_error,rtol=1e-4,atol=1e-4,argmax_equal=True,probe_ids=ids)
    finally:del reference


def generate(instance,paths,prompt,*,observers=True,verify_cache=False):
    import torch
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import adapters
    lm=instance.model.text_model.model;decoder=lm.model
    spec=registry.MODELS[instance._s2_eval_model];expected=list(spec['schedule'])
    logical=len(expected)
    reentry_positions=[28,43]
    expected_adapters = ([(i,None) for i in range(13)] +
        [(i,b) for b in (None,*adapters.BANKS) for i in range(13,28)] + [(i,None) for i in range(28,32)])
    captured={};trace=[];bank_trace=[];reentry_calls=[];reentry_norm_calls=[];norm_calls=[];handles=[]
    metadata=dict(audio=[],audio_backend=dict(audio.BACKEND),
                  checked_forwards=0,audio_encoder_calls=0,logical_layers=logical,cache_slots=logical)
    original=lm.generate;had='generate' in lm.__dict__;old=lm.__dict__.get('generate')
    def mono(_m,values):metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]),resampled_samples=int(values[0].shape[-1])))
    def crop(_m,_v,out):metadata['audio'][-1]['processed_waveform']=tensor_fingerprint(out[0])
    def features(_m,_v,out):metadata['audio'][-1]['features']={k:tensor_fingerprint(v) for k,v in out.items()}
    def encoder(_m,_v,out):
        metadata['audio_encoder_calls']+=1
        if out[0].shape[1:]!=(50,384) or not torch.isfinite(out[0]).all():raise ValueError('invalid native audio encoder output')
    def begin(_m,_v,kw):
        trace.clear();bank_trace.clear();reentry_calls.clear();reentry_norm_calls.clear();norm_calls.clear()
        if not kw.get('use_cache',lm.config.use_cache):raise ValueError('native generation disabled cache')
    def layer_begin(_m,_v,i):
        trace.append(i)
        bank = None
        if 13 <= i < 28:
            values = [m.active_bank for m in adapters.modules(_m)]
            if len(set(values)) != 1:raise ValueError('mixed LoRA banks within one physical block')
            bank = values[0]
        bank_trace.append((i,bank))
    def finish(_m,_v,out):
        cache=out.past_key_values
        if (trace!=expected or reentry_calls!=reentry_positions or reentry_norm_calls!=reentry_positions
                or len(norm_calls)!=1 or decoder.last_cache_trace!=tuple(range(logical))
                or decoder.last_layer_trace!=tuple(expected) or decoder.last_gate_trace!=(2,3)
                or bank_trace!=expected_adapters or decoder.last_adapter_trace!=tuple(expected_adapters)
                or decoder.last_reentry_trace!=(('pass2',28,13),('pass3',43,13))
                or cache is None or len(cache)!=logical
                or tuple(cache.get_seq_length(i) for i in range(logical))!=decoder.last_cache_lengths
                or len(set(decoder.last_cache_lengths))!=1 or out.logits.dtype!=torch.float32
                or not torch.isfinite(out.logits[:,-1]).all()):raise ValueError(f'invalid {logical}-block/two-reentry/one-finalnorm/cache inference trace')
        adapters.audit(decoder)
        metadata['checked_forwards']+=1
        metadata.update(adapter_trace=bank_trace.copy(),reentry_trace=list(decoder.last_reentry_trace),
            reentry_projection_calls=len(reentry_calls),reentry_norm_calls=len(reentry_norm_calls))
    def capture(**kw):
        prefix=kw['inputs_embeds'];mask=kw['attention_mask']
        if prefix.dtype!=torch.float32 or not torch.isfinite(prefix).all():raise ValueError('invalid native FP32 prefix')
        captured.update(prefix=tensor_fingerprint(prefix),prefix_attention_mask=mask[0].cpu().tolist())
        if verify_cache:
            # Direct decoder probes do not enter the outer LM's counters;
            # its next pre-hook clears all layer/gate/norm probe traces.
            captured['cache_reference']=cache_reference(instance,prefix,mask)
        output=original(**kw);captured['generated_token_ids']=output[0].cpu().tolist()
        return output
    started=time.monotonic();lm.generate=capture
    try:
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono),instance.crop_or_pad.register_forward_hook(crop),
                        instance.feature_extractor.register_forward_hook(features),instance.model.audio_encoder.register_forward_hook(encoder),
                        lm.register_forward_pre_hook(begin,with_kwargs=True),lm.register_forward_hook(finish),
                        decoder.reentry.projection.register_forward_hook(lambda *_:reentry_calls.append(len(trace))),
                        decoder.reentry.norm.register_forward_hook(lambda *_:reentry_norm_calls.append(len(trace))),
                        decoder.norm.register_forward_hook(lambda *_:norm_calls.append(1))]
            for i,layer in enumerate(decoder.layers):handles.append(layer.register_forward_pre_hook(lambda _m,_v,i=i:layer_begin(_m,_v,i)))
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):text=instance(audio=paths,prompt=prompt)
    finally:
        if had:lm.generate=old
        else:del lm.generate
        for handle in handles:handle.remove()
    ids=captured['generated_token_ids'];mapped=[instance.model.text_model.tokens_map[i] for i in ids]
    decoded=instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=True)
    if (decoded.strip()!=text or not 1<=len(ids)<=100 or 0 in ids and ids.index(0)!=len(ids)-1
            or ids[-1]!=0 and len(ids)!=100):
        raise ValueError('native generation decode/max100/EOS differs')
    if observers and (metadata['audio_encoder_calls']!=1 or metadata['checked_forwards']!=len(ids)):
        raise ValueError('audio encoder/generation call counts differ')
    normalized=instance._normalise_prompt(prompt)+' answer: '
    captured.update(generated_original_token_ids=mapped,generated_text=text,generated_text_before_strip=decoded,
        generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=False),
        prompt_normalized=normalized,prompt_token_ids=instance._tokenize(normalized)['input_ids'][0].cpu().tolist(),
        stop_reason='eos_token' if ids[-1]==0 else 'max_new_tokens',generation_seconds=time.monotonic()-started,**metadata)
    return captured


def audit_inputs(instance, args, catalog):
    """Validate the complete native prompts; training's500-token cap is irrelevant."""
    from samsone356m_adqa_eval.data import AdmissionError
    lengths, fingerprints, errors = [], [], []
    context = instance.model.text_model.model.config.max_position_embeddings
    for row in catalog:
        try:
            normalized = instance._normalise_prompt(row['prompt']) + ' answer: '
            ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
            length = 52 + len(ids)
            if not ids or 0 in ids or length + 100 > context:
                raise ValueError('empty/EOS-containing prompt or prompt+100 exceeds model context; no truncation')
            lengths.append(length)
            fingerprints.append(dict(id=row['id'], prompt_normalized=normalized, prompt_token_ids=ids))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1, id=row['id'], error=str(exc)))
    if errors:
        raise AdmissionError('native_text', errors)
    return dict(status='PASS', rows=len(catalog), prompt_width_min=min(lengths), prompt_width_max=max(lengths),
                native_prompt_sha256=common.sha(fingerprints), gold_used=False, truncation=False,
                question_options_split=False, context_limit=context, max_new_tokens=100)
