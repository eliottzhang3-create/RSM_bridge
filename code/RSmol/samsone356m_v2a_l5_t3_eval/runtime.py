"""Native frontend plus explicit V2-A and optional Loop2 LoRA full-prefix decode."""
import importlib
import time
from samsone_stage1 import common, audio
from samsone_stage1.runtime import tensor_fingerprint
from . import registry
from .loading import training_modules, checkpoint_contract, audit_architecture, restore_state, construct, encoder_identity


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
    spec=registry.MODELS[instance._v2a_l5_t3_eval_model]
    if bool(spec['acoustic'] or spec['repool'])!=(context is not None):raise ValueError('explicit per-question V2-A context required')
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
    spec=registry.MODELS[instance._v2a_l5_t3_eval_model]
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
    def block(value, i, loop=None):
        from torch.func import functional_call
        layer = core.layers[i]
        kw = dict(attention_mask=causal, position_ids=pos, past_key_value=None, cache_position=positions, position_embeddings=rope)
        replacements = {}
        if spec['lora'] and spec['core'][0] <= i < spec['core'][1]:
            for name in spec['lora']['targets']:
                m = layer.get_submodule(name)
                if m.active: raise ValueError('independent effective-W reference requires inactive adapters')
                if loop == 1: replacements[name+'.weight'] = m.weight+2.*(m.lora_B@m.lora_A)
        return (functional_call(layer, replacements, (value,), kw) if replacements else layer(value, **kw))*valid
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
                hidden = block(hidden, i, loop)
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
    spec=registry.MODELS[instance._v2a_l5_t3_eval_model]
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
    model = instance._v2a_l5_t3_eval_model
    spec=registry.MODELS[model]
    expected = list(spec['schedule'])
    captured, handles = {}, []
    acoustic_context=None;valid_samples=[];raw_calls=[]
    branch=bool(spec['acoustic'] or spec['repool'])
    if branch:
        from . import query
        if sample is None or sample['prompt']!=prompt:raise ValueError('original structured sample required for V2-A')
        from . import repool_query
        option_query=(repool_query if spec['repool'] else query).describe(instance,sample)
    clip_count = len(paths)
    if not 1 <= clip_count <= 3:
        raise ValueError('MMAU-Pro requires1..3 original ordered clips')
    normalized = instance._normalise_prompt(prompt)+' answer: '
    prompt_ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
    metadata = dict(model_policy_sha256=registry.policy_sha(model),encoder_weight_sha256=instance._encoder_weight_sha256,projector_calls=0,model_variant=spec['variant'],checkpoint_step=spec['step'],branch_policy_sha256=common.sha(spec['repool']),audio=[], audio_count=clip_count, audio_backend=dict(audio.BACKEND), checked_forwards=0, audio_encoder_calls=0,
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
        trace, norms, routers, projections, acoustic_calls, active, p2calls, generation_handles = [], [], [], [], [], [], [], []
        def begin(_m, _v, keys):
            trace.clear(); norms.clear(); routers.clear(); projections.clear(); acoustic_calls.clear(); active.clear(); p2calls.clear()
            if keys.get('use_cache') is not False or keys.get('past_key_values') is not None:
                raise ValueError('full-prefix generation unexpectedly used KV cache')
            if keys['inputs_embeds'].shape[1] != prefix.shape[1]+metadata['checked_forwards']:
                raise ValueError('generation omitted original prefix or reused hidden states')
        def finish(_m, _v, out):
            expected_routers = list(spec['routers'])
            if (trace != expected or norms != [1] or routers != expected_routers or out.past_key_values is not None
                    or projections != ([1] if spec['output_projection'] else [])
                    or acoustic_calls != ([1] if branch else [])
                    or active != ([False]*105+[True]*105 if spec['lora'] else []) or p2calls != [1,1]
                    or out.logits.dtype != torch.float32 or not bool(torch.isfinite(out.logits[:, -1]).all())):
                raise ValueError('invalid layer/router/final-norm/no-cache inference trajectory')
            if spec['lora']: importlib.import_module(spec['package']+'.lora').validate(core)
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
                        generation_handles.append(core.repool.projector2.register_forward_hook(lambda *_:p2calls.append(1)))
                    if spec['lora']:
                        for i in range(*spec['core']):
                            for name in spec['lora']['targets']:
                                generation_handles.append(core.layers[i].get_submodule(name).register_forward_pre_hook(lambda m,_v:active.append(m.active)))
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
    def projector(_m,_v,out):
        metadata['projector_calls'] += 1
        if metadata['projector_calls'] != 1 or out[0].shape != (clip_count,50,lm.config.hidden_size):
            raise ValueError('one batched P1 projection per question required')
        captured['projector_output'] = tensor_fingerprint(out[0])
    started = time.monotonic()
    lm.generate = capture
    try:
        if branch:
            handles += [instance.crop_or_pad.register_forward_hook(effective_length),
                instance.model.audio_encoder.encoder.register_forward_hook(raw_encoder)]
        if spec['repool']:handles.extend([instance.model.audio_encoder.pooler.register_forward_hook(native_average),instance.model.projector.register_forward_hook(projector)])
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
        stop_reason='eos_token' if ids[-1] == 0 else 'max_new_tokens', generation_seconds=time.monotonic()-started,
        lora_trace=dict(off=105,on=105,restored_inactive=True) if spec['lora'] and observers else None, **metadata)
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
