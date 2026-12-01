"""Strict model-only restoration of the three merged-data final checkpoints."""
import copy
import importlib
import time
from samsone_stage1 import common,runtime as native
from . import registry


def checkpoint_contract(saved,model):
    from mizar_s3_data_prepare.io_utils import digest
    spec=registry.MODELS[model]
    c=saved.get('contract',{});recipe=c.get('recipe',{});g=c.get('geometry',{})
    if (saved.get('schema_version')!=spec['schema'] or saved.get('route')!=spec['route']
            or recipe.get('route')!=spec['route'] or saved.get('total_step')!=registry.STEP
            or saved.get('cursor')!=[2,0] or saved.get('epochs')!=2 or saved.get('precision')!='float32'
            or saved.get('autocast') is not False or saved.get('grad_scaler','missing') is not None
            or g.get('total_steps')!=registry.STEP or g.get('steps_per_epoch')!=6168
            or g.get('rows')!=789456 or g.get('global_batch_size')!=128 or g.get('epochs')!=2
            or recipe.get('training_data_format')!=registry.TRAINING_FORMAT
            or recipe.get('epochs')!=2 or recipe.get('dtype')!='float32'
            or recipe.get('max_sequence_tokens')!=500
            or recipe.get('physical_layers')!=30 or recipe.get('embedding_trainable') is not False
            or recipe.get('tied_output_head_trainable') is not False or recipe.get('sep_trainable') is not False):
        raise ValueError('expected registered merged-data route, complete step12336/cursor[2,0], native30 FP32 frozen embedding model')
    if saved.get('contract_sha256')!=digest(c):
        raise ValueError('saved training contract checksum differs from its own recorded contents')
    recurrence=recipe.get('recurrence')
    expected=dict(layers_one_based=[i+1 for i in spec['core']],passes=3,schedule_zero_based=list(spec['schedule']),logical_layers=len(spec['schedule']),
                  gate='sigmoid(Linear(cat(candidate, previous), dim=-1)); g*candidate+(1-g)*previous',
                  gate_shared=True,gate_calls=3,gate_first_pass=True,gate_output='token_and_channel',
                  gate_scope='all sequence positions',detach=False,final_norm_calls=1)
    if model=='full':
        if recurrence is not None:raise ValueError('single-pass checkpoint unexpectedly declares recurrence')
    elif not isinstance(recurrence,dict) or any(recurrence.get(k)!=v for k,v in expected.items()):
        raise ValueError('checkpoint recurrent schedule/shared concat gate architecture differs for '+model)
    return dict(route=saved['route'],schema_version=saved['schema_version'],step=saved['total_step'],cursor=saved['cursor'],
                geometry=g,training_data_format=recipe['training_data_format'],training_dataset_seal_recorded=c.get('dataset_seal'),
                training_code_recorded=c.get('code'),training_contract_sha_recorded=saved.get('contract_sha256'),
                training_sha_gate=False,training_dataset_checked=False,optimizer_restored=False,rng_restored=False)


def restore_state(audio_lm,saved,model):
    """Never invoke training checkpoint.validate: no optimizer/data/code gates."""
    import torch
    state=saved.get('state_dict')
    if not isinstance(state,dict) or not state or not all(k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* model state is required')
    stripped={k.removeprefix('audio_lm.'):v for k,v in state.items()};current=audio_lm.state_dict()
    if set(stripped)!=set(current):
        raise ValueError(f'model inventory differs: missing={sorted(set(current)-set(stripped))}, extra={sorted(set(stripped)-set(current))}')
    trainable=importlib.import_module(registry.MODELS[model]['package']+'.model').trainable_name
    for name,value in stripped.items():
        target=current[name]
        if (not torch.is_tensor(value) or value.shape!=target.shape or value.dtype!=target.dtype
                or value.is_floating_point() and value.dtype!=torch.float32 or not bool(torch.isfinite(value).all())):
            raise ValueError('model tensor shape/dtype/finite differs: '+name)
        if not trainable('audio_lm.'+name) and not torch.equal(value,target):
            raise ValueError('frozen original encoder/SEP/embedding state changed: '+name)
    aliases=('text_model.model.model.embed_tokens.weight','text_model.model.lm_head.weight','text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]],stripped[name]) for name in aliases):raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped,strict=True)
    for name,value in audio_lm.state_dict().items():
        if not torch.equal(value,stripped[name]):raise ValueError('restored value differs: '+name)
    if audio_lm.text_model.embedding_layer.weight is not audio_lm.text_model.model.lm_head.weight:
        raise ValueError('native embedding/output Parameter tie lost')
    return dict(state_entries=len(stripped),strict_load=True,loaded_values_exact=True,frozen_original_state_verified=True,
                tied_weights=True,trained_gate_loaded=model!='full')


def construct(args,device='cpu',dtype='float32'):
    import torch
    if dtype!='float32':raise ValueError('FP32 evaluation is required')
    baseline_args=copy.copy(args);baseline_args.checkpoint=args.initial_checkpoint
    instance,audit=native.construct(baseline_args,device='cpu',dtype='float32')
    if args.model!='full':
        training=importlib.import_module(registry.MODELS[args.model]['package']+'.recurrent')
        training.install(instance.model.text_model.model)
    before=args.checkpoint.stat()
    signature=(before.st_size,before.st_mtime_ns)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    restored=checkpoint_contract(saved,args.model)
    if saved['contract'].get('initialization',{}).get('sha256')!=audit['checkpoint_sha256']:
        raise ValueError('training checkpoint initialization differs from the original Samsone reference')
    restored.update(restore_state(instance.model,saved,args.model))
    del saved
    after=args.checkpoint.stat()
    if signature!=(after.st_size,after.st_mtime_ns):raise ValueError('checkpoint changed while loading')
    if args.model!='full':
        from .recurrent import enable
        enable(instance.model.text_model.model,args.model)
    lm=instance.model.text_model.model
    lm.config.use_cache=True;lm.generation_config.use_cache=True
    instance.device=torch.device(device);instance.dtype=torch.float32
    if instance.device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device);torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device,dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype!=torch.float32 for p in instance.model.parameters()):
        raise ValueError('complete inference model must be eval/frozen/FP32')
    initial_sha=audit['checkpoint_sha256']
    audit.update(checkpoint=str(args.checkpoint),checkpoint_sha256=common.file_sha(args.checkpoint),
                 initial_checkpoint=str(args.initial_checkpoint),initial_checkpoint_sha256=initial_sha,
                 destination_dtype='float32',source_dtypes=['torch.float32'],s2_restore=restored,
                 text_config=lm.config.to_dict(),physical_layers=30,logical_layers=len(registry.MODELS[args.model]['schedule']),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(schedule=list(registry.MODELS[args.model]['schedule']),gate_calls=0 if args.model=='full' else 3,
                                recurrent_layers_one_based=[i+1 for i in registry.MODELS[args.model]['core']],
                                use_cache=True,cache_slots=len(registry.MODELS[args.model]['schedule']),model=args.model))
    instance._s2_eval_model=args.model
    return instance,audit


def cache_reference(instance,prefix,mask):
    """Actual prefix plus two incremental steps vs unchanged training decoder."""
    import torch
    training=importlib.import_module(registry.MODELS[instance._s2_eval_model]['package']+'.recurrent')
    decoder=instance.model.text_model.model.model;lm=instance.model.text_model.model
    reference=copy.deepcopy(decoder).eval();reference.__class__=training.RecurrentDecoder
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
    if instance._s2_eval_model=='full':return native.generate(instance,paths,prompt,observers=observers)
    lm=instance.model.text_model.model;decoder=lm.model
    spec=registry.MODELS[instance._s2_eval_model];expected=list(spec['schedule'])
    logical=len(expected)
    gate_positions=[i+1 for i,physical in enumerate(expected) if physical==spec['core'][-1]]
    captured={};trace=[];gate_calls=[];norm_calls=[];handles=[]
    metadata=dict(audio=[],audio_backend=dict(__import__('samsone_stage1.audio',fromlist=['BACKEND']).BACKEND),
                  checked_forwards=0,audio_encoder_calls=0,logical_layers=logical,cache_slots=logical)
    original=lm.generate;had='generate' in lm.__dict__;old=lm.__dict__.get('generate')
    def mono(_m,values):metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]),resampled_samples=int(values[0].shape[-1])))
    def crop(_m,_v,out):metadata['audio'][-1]['processed_waveform']=native.tensor_fingerprint(out[0])
    def features(_m,_v,out):metadata['audio'][-1]['features']={k:native.tensor_fingerprint(v) for k,v in out.items()}
    def encoder(_m,_v,out):
        metadata['audio_encoder_calls']+=1
        if out[0].shape[1:]!=(50,384) or not torch.isfinite(out[0]).all():raise ValueError('invalid native audio encoder output')
    def begin(_m,_v,kw):
        trace.clear();gate_calls.clear();norm_calls.clear()
        if not kw.get('use_cache',lm.config.use_cache):raise ValueError('native generation disabled cache')
    def finish(_m,_v,out):
        if (trace!=expected or gate_calls!=gate_positions or len(norm_calls)!=1 or decoder.last_cache_trace!=tuple(range(logical))
                or decoder.last_layer_trace!=tuple(expected) or decoder.last_gate_trace!=(1,2,3)
                or len(set(decoder.last_cache_lengths))!=1 or out.logits.dtype!=torch.float32
                or not torch.isfinite(out.logits[:,-1]).all()):raise ValueError(f'invalid {logical}-block/three-gate/one-norm/cache inference trace')
        metadata['checked_forwards']+=1
    def capture(**kw):
        prefix=kw['inputs_embeds'];mask=kw['attention_mask']
        if prefix.dtype!=torch.float32 or not torch.isfinite(prefix).all():raise ValueError('invalid native FP32 prefix')
        captured.update(prefix=native.tensor_fingerprint(prefix),prefix_attention_mask=mask[0].cpu().tolist())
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
                        decoder.shared_gate.register_forward_hook(lambda *_:gate_calls.append(len(trace))),
                        decoder.norm.register_forward_hook(lambda *_:norm_calls.append(1))]
            for i,layer in enumerate(decoder.layers):handles.append(layer.register_forward_pre_hook(lambda _m,_v,i=i:trace.append(i)))
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):text=instance(audio=paths,prompt=prompt)
    finally:
        if had:lm.generate=old
        else:del lm.generate
        for handle in handles:handle.remove()
    ids=captured['generated_token_ids'];mapped=[instance.model.text_model.tokens_map[i] for i in ids]
    decoded=instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=True)
    if decoded.strip()!=text or not 1<=len(ids)<=100 or 0 in ids and ids.index(0)!=len(ids)-1:
        raise ValueError('native generation decode/max100/EOS differs')
    if observers and (metadata['audio_encoder_calls']!=1 or metadata['checked_forwards']!=len(ids)):
        raise ValueError('audio encoder/generation call counts differ')
    normalized=instance._normalise_prompt(prompt)+' answer: '
    captured.update(generated_original_token_ids=mapped,generated_text=text,generated_text_before_strip=decoded,
        generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=False),
        prompt_normalized=normalized,prompt_token_ids=instance._tokenize(normalized)['input_ids'][0].cpu().tolist(),
        stop_reason='eos_token' if ids[-1]==0 else 'max_new_tokens',generation_seconds=time.monotonic()-started,**metadata)
    return captured
