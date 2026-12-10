"""Strict schema10/11 restoration; unchanged FP32 public generation."""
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
        raise ValueError('nested two-pass outer/inner adapter configuration differs')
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
    enable(lm, args.model)
    lm.config.use_cache = True; lm.generation_config.use_cache = True
    instance.device = torch.device(device); instance.dtype = torch.float32
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device); torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('complete inference model must be eval/frozen/FP32')
    spec = registry.MODELS[args.model]
    schedule = spec['blocks']
    initial_sha = audit['checkpoint_sha256']
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=trained_sha,
                 initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=initial_sha,
                 destination_dtype='float32', source_dtypes=['torch.float32'], s2_restore=restored,
                 state_entries=restored['state_entries'], implementation='strict_schema10_11_nested_outer_inner_model_only_restore',
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(schedule),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(model=args.model, schedule=list(schedule), use_cache=True, cache_slots=len(spec['attentions'])))
    audit['adapter_config'] = lm.model.adapter_config.to_dict()
    audit['execution'].update(final_norm_calls=1, primary_banks=224, outer_banks=77,
        inner_banks=len(spec['inner_paths'])*4, reentry_steps=[2],
        attention_calls_per_forward=len(spec['attentions']), ffn_calls_per_forward=43,
        inner_gates=len(spec['inner_paths']), audio_prefix=52,
        lora_merge=False, traversal='0..16;17..27 outer1;17..27 outer2 text;28..31',
        late_inner_prefix='current same-layer/same-outer main KV through final cue colon')
    instance._s2_eval_model = args.model
    return instance, audit


def audit_inputs(instance,args,catalog):
    from .split import audit
    return audit(instance,catalog)


def cache_reference(instance,prefix,mask,answer_prefix_length):
    """Actual training forward vs cached prefill and two incremental positions."""
    import torch
    key=instance._s2_eval_model;spec=registry.MODELS[key]
    training=importlib.import_module(spec['package']+'.recurrent')
    lm=instance.model.text_model.model; reference=copy.copy(lm.model)
    reference.__class__=training.RecurrentDecoder;reference.config=copy.deepcopy(lm.config)
    reference.config.use_cache=False;reference.collect_diagnostics=False
    whole,whole_mask,past,error,ids=prefix,mask,None,0.,[]
    try:
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):
            for step in range(3):
                actual=lm.model(inputs_embeds=prefix if step==0 else embed,attention_mask=whole_mask,
                    past_key_values=past,use_cache=True,answer_prefix_length=answer_prefix_length)
                past=actual.past_key_values
                expected=reference(inputs_embeds=whole,attention_mask=whole_mask,use_cache=False,
                    answer_prefix_length=answer_prefix_length)
                got=lm.lm_head(actual.last_hidden_state[:,-1]);want=lm.lm_head(expected.last_hidden_state[:,-1])
                torch.testing.assert_close(got,want,rtol=1e-4,atol=1e-4)
                if not torch.equal(got.argmax(-1),want.argmax(-1)):
                    raise ValueError('nested cache/training source greedy token differs')
                past.audit(whole.shape[1]);error=max(error,float((got-want).abs().max()))
                token=got.argmax(-1);ids.append(int(token.item()));embed=lm.get_input_embeddings()(token[:,None])
                whole=torch.cat((whole,embed),1);whole_mask=torch.cat((whole_mask,torch.ones_like(whole_mask[:,:1])),1)
        return dict(status='PASS',steps=3,reference=training.__name__+'.RecurrentDecoder',
            max_abs_logit_error=error,rtol=1e-4,atol=1e-4,argmax_equal=True,probe_ids=ids,
            shared_immutable_parameters=True,cache_slots=len(spec['attentions']),answer_prefix_length=answer_prefix_length)
    finally:
        del reference


def generate(instance,paths,prompt,*,question=None,observers=True,verify_cache=False):
    import torch
    from .split import describe
    from .decoder import NestedCache,bank_name
    key=instance._s2_eval_model;spec=registry.MODELS[key]
    lm=instance.model.text_model.model;d=lm.model
    text_audit=describe(instance,prompt); p=text_audit['answer_prefix_length'];count=len(spec['attentions'])
    captured,handles,trace,ffns,norms={},[],[],[],[]
    metadata=dict(audio=[],audio_backend=dict(audio.BACKEND),checked_forwards=0,audio_encoder_calls=0,
        physical_layers=32,logical_layers=43,attention_calls_per_forward=count,ffn_calls_per_forward=43,cache_slots=count)
    original=lm.generate;had='generate' in lm.__dict__;old=lm.__dict__.get('generate')
    def mono(_m,v):
        metadata['audio'].append(dict(resampled_channels=int(v[0].shape[0]),resampled_samples=int(v[0].shape[-1])))
    def crop(_m,_v,out):metadata['audio'][-1]['processed_waveform']=tensor_fingerprint(out[0])
    def features(_m,_v,out):metadata['audio'][-1]['features']={k:tensor_fingerprint(v) for k,v in out.items()}
    def encoder(_m,_v,out):
        metadata['audio_encoder_calls']+=1
        if out[0].shape[1:]!=(50,384) or not torch.isfinite(out[0]).all():raise ValueError('invalid native audio encoder output')
    def begin(_m,_v,kw):
        trace.clear();ffns.clear();norms.clear()
        if not kw.get('use_cache',lm.config.use_cache):raise ValueError('public generation disabled cache')
    def finish(_m,_v,out):
        d.verify_execution()
        expected=tuple((i,bank_name(key,g,r)) for i,g,r in spec['attentions'])
        expected_ffn=tuple((i,'primary' if g==1 else 'outer_g2') for i,g in spec['blocks'])
        if tuple(trace)!=expected or tuple(ffns)!=expected_ffn or len(norms)!=1:
            raise ValueError('observed nested attention/FFN/final norm differs')
        if (out.logits.dtype!=torch.float32 or not torch.isfinite(out.logits[:,-1]).all()
                or not isinstance(out.past_key_values,NestedCache) or len(out.past_key_values)!=count):
            raise ValueError('public nested logits/cache inventory differs')
        metadata['checked_forwards']+=1
    def capture(**kw):
        prefix=kw['inputs_embeds'];mask=kw['attention_mask']
        if prefix.dtype!=torch.float32 or not torch.isfinite(prefix).all() or prefix.shape[1]!=text_audit['full_prompt_length'] or not bool((mask==1).all()):
            raise ValueError('public native prefix/whole prompt differs')
        captured.update(prefix=tensor_fingerprint(prefix),prefix_attention_mask=mask[0].cpu().tolist())
        if verify_cache:captured['cache_reference']=cache_reference(instance,prefix,mask,p)
        out=original(**kw,past_key_values=NestedCache(key,p))
        captured['generated_token_ids']=out[0].cpu().tolist()
        return out
    started=time.monotonic();lm.generate=capture
    try:
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono),instance.crop_or_pad.register_forward_hook(crop),
                instance.feature_extractor.register_forward_hook(features),instance.model.audio_encoder.register_forward_hook(encoder),
                lm.register_forward_pre_hook(begin,with_kwargs=True),lm.register_forward_hook(finish),d.norm.register_forward_hook(lambda *_:norms.append(1))]
            for i,layer in enumerate(d.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(lambda m,_v,i=i:trace.append((i,m.q_proj.active_bank))))
                handles.append(layer.mlp.register_forward_pre_hook(lambda m,_v,i=i:ffns.append((i,m.gate_proj.active_bank))))
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):text=instance(audio=paths,prompt=prompt)
    finally:
        if had:lm.generate=old
        else:del lm.generate
        for h in handles:h.remove()
    ids=captured['generated_token_ids'];mapped=[instance.model.text_model.tokens_map[i] for i in ids]
    decoded=instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=True)
    if (decoded.strip()!=text or not 1<=len(ids)<=100 or 0 in ids and ids.index(0)!=len(ids)-1
            or ids[-1]!=0 and len(ids)!=100):raise ValueError('native decode/max100/EOS differs')
    if observers and (metadata['audio_encoder_calls']!=1 or metadata['checked_forwards']!=len(ids)):
        raise ValueError('audio encoder/generation call counts differ')
    captured.update(generated_original_token_ids=mapped,generated_text=text,generated_text_before_strip=decoded,
        generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=False),
        prompt_normalized=text_audit['prompt_normalized'],prompt_token_ids=text_audit['prompt_token_ids'],
        stop_reason='eos_token' if ids[-1]==0 else 'max_new_tokens',generation_seconds=time.monotonic()-started,
        answer_colon_space_split=text_audit,**metadata)
    return captured



