"""Strict schema8 model restoration and unchanged FP32 public generation."""
import copy
import importlib
import time
from samsone_stage1 import common, audio
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_eval import runtime as native
from . import registry
from samsone356m_suffix_kv_eval import split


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
        raise ValueError('layer-local attention2 formula/adapter configuration differs')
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
                 state_entries=restored['state_entries'], implementation='samsone356m_layer_attn2_eval_model_only_restore_native_generation',
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(schedule),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(model=args.model, schedule=list(schedule), use_cache=True, cache_slots=49))
    audit['adapter_config'] = lm.model.adapter_config.to_dict()
    audit['execution'].update(final_norm_calls=1, attention_calls=49, ffn_calls=32,
        selected_layers_one_based=[i+1 for i in registry.SELECTED],
        prefix='SEP/audio50/SEP/Question', suffix='ordered Options/answer cue/generated answer',
        prefix_kv='immutable layer-local first-primary post-RoPE KV',
        suffix_kv='independent primary and attn_t2 histories', lora_merge=False,
        gate='checkpoint learned sigmoid logits; applied to second attention before its residual')
    instance._s2_eval_model = args.model
    return instance, audit


def audit_inputs(instance, args, catalog):
    from samsone356m_adqa_eval.runtime import audit_inputs as native_text_audit
    from samsone356m_adqa_eval.data import AdmissionError
    result = native_text_audit(instance, args, catalog)
    descriptions, errors = [], []
    for row in catalog:
        try:
            descriptions.append(dict(id=row['id'], **split.for_instance(instance, row['prompt'], row['question'])))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1, id=row['id'], error=str(exc)))
    if errors:
        raise AdmissionError('Question_Options_split', errors)
    result.update(question_options_split=True, split_catalog_sha256=common.sha(descriptions),
                  training_decoder_reference_width_limit=1000)
    return result


def cache_reference(instance,prefix,mask,prefix_length):
    """Actual prefix plus two incremental steps vs unchanged training decoder."""
    import torch
    training=importlib.import_module(registry.MODELS[instance._s2_eval_model]['package']+'.recurrent')
    decoder=instance.model.text_model.model.model;lm=instance.model.text_model.model
    reference=copy.copy(decoder);reference.__class__=training.LayerAttentionDecoder
    reference.config=copy.deepcopy(reference.config);reference.config.use_cache=False
    reference.collect_diagnostics=False
    from .decoder import AttentionCache
    whole=prefix;whole_mask=mask;past=AttentionCache(prefix_length);max_error=0.;ids=[]
    try:
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):
            for step in range(3):
                inputs=prefix if step==0 else next_embed
                cached=decoder(inputs_embeds=inputs,attention_mask=whole_mask,past_key_values=past,use_cache=True)
                past=cached.past_key_values
                full=reference(inputs_embeds=whole,attention_mask=whole_mask,use_cache=False,prefix_length=prefix_length)
                cached_logits=lm.lm_head(cached.last_hidden_state[:,-1]);full_logits=lm.lm_head(full.last_hidden_state[:,-1])
                torch.testing.assert_close(cached_logits,full_logits,rtol=1e-4,atol=1e-4)
                if not torch.equal(cached_logits.argmax(-1),full_logits.argmax(-1)):raise ValueError('cache/reference greedy token differs')
                max_error=max(max_error,float((cached_logits-full_logits).abs().max()))
                # Test continuation even if the comparison token happens to be EOS.
                token=cached_logits.argmax(-1);ids.append(int(token.item()))
                next_embed=lm.get_input_embeddings()(token.unsqueeze(-1))
                whole=torch.cat((whole,next_embed),1)
                whole_mask=torch.cat((whole_mask,torch.ones_like(whole_mask[:,:1])),1)
        return dict(status='PASS',reference=training.__name__+'.LayerAttentionDecoder_no_cache',steps=3,
                    max_abs_logit_error=max_error,rtol=1e-4,atol=1e-4,argmax_equal=True,probe_ids=ids,
                    prefix_length=prefix_length,logical_slots=49)
    finally:del reference


def generate(instance,paths,prompt,*,question,observers=True,verify_cache=False):
    import torch
    lm=instance.model.text_model.model;decoder=lm.model
    description=split.for_instance(instance,prompt,question)
    logical=49
    captured={};trace=[];gate_calls=[];norm_calls=[];handles=[]
    metadata=dict(audio=[],audio_backend=dict(audio.BACKEND),
                  checked_forwards=0,audio_encoder_calls=0,physical_layers=32,logical_layers=32,
                  attention_calls_per_forward=49,ffn_calls_per_forward=32,cache_slots=logical)
    original=lm.generate;had='generate' in lm.__dict__;old=lm.__dict__.get('generate')
    def mono(_m,values):metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]),resampled_samples=int(values[0].shape[-1])))
    def crop(_m,_v,out):metadata['audio'][-1]['processed_waveform']=tensor_fingerprint(out[0])
    def features(_m,_v,out):metadata['audio'][-1]['features']={k:tensor_fingerprint(v) for k,v in out.items()}
    def encoder(_m,_v,out):
        metadata['audio_encoder_calls']+=1
        if out[0].shape[1:]!=(50,384) or not torch.isfinite(out[0]).all():raise ValueError('invalid native audio encoder output')
    def begin(_m,_v,kw):
        trace.clear();gate_calls.clear();norm_calls.clear()
        if not kw.get('use_cache',lm.config.use_cache):raise ValueError('native generation disabled cache')
    def finish(_m,_v,out):
        cache=out.past_key_values
        decoder.verify_execution()
        if (tuple(trace) != registry.ATTENTION_SCHEDULE or tuple(gate_calls) != registry.SCHEDULE
                or len(norm_calls) != 1):
            raise ValueError('observed49 attention/32 FFN/one norm execution differs')
        if (cache is None or len(cache)!=logical
                or tuple(cache.get_seq_length(i) for i in range(logical))!=decoder.last_cache_lengths
                or len(set(decoder.last_cache_lengths))!=1 or out.logits.dtype!=torch.float32
                or not torch.isfinite(out.logits[:,-1]).all()):
            raise ValueError('invalid native logits or logical KV cache inventory')
        metadata['checked_forwards']+=1
    def capture(**kw):
        prefix=kw['inputs_embeds'];mask=kw['attention_mask']
        if prefix.dtype!=torch.float32 or not torch.isfinite(prefix).all():raise ValueError('invalid native FP32 prefix')
        captured.update(prefix=tensor_fingerprint(prefix),prefix_attention_mask=mask[0].cpu().tolist())
        if verify_cache:
            # Direct decoder probes do not enter the outer LM's counters;
            # its next pre-hook clears all layer/gate/norm probe traces.
            captured['cache_reference']=cache_reference(instance,prefix,mask,description['prefix_length'])
        from .decoder import AttentionCache
        if prefix.shape[1]!=description['full_prompt_length'] or not bool((mask==1).all()):
            raise ValueError('public assembled audio/text sequence differs from the explicit split')
        output=original(**kw,past_key_values=AttentionCache(description['prefix_length']))
        captured['generated_token_ids']=output[0].cpu().tolist()
        return output
    started=time.monotonic();lm.generate=capture
    try:
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono),instance.crop_or_pad.register_forward_hook(crop),
                        instance.feature_extractor.register_forward_hook(features),instance.model.audio_encoder.register_forward_hook(encoder),
                        lm.register_forward_pre_hook(begin,with_kwargs=True),lm.register_forward_hook(finish),
                        decoder.norm.register_forward_hook(lambda *_:norm_calls.append(1))]
            for i,layer in enumerate(decoder.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(
                    lambda m,_v,i=i:trace.append((i,m.q_proj.active_bank))))
                handles.append(layer.mlp.register_forward_pre_hook(lambda _m,_v,i=i:gate_calls.append(i)))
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
        stop_reason='eos_token' if ids[-1]==0 else 'max_new_tokens',generation_seconds=time.monotonic()-started,
        question_options_split=description,**metadata)
    return captured
