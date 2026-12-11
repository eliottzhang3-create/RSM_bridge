"""Strict schema12 restoration and unchanged public FP32 dual-stage generation."""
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
        raise ValueError('v2 dual-stage recurrence and independent rank16 LoRA configuration differ')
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
                 state_entries=restored['state_entries'], implementation='dual_delta_v2_schema12_model_only_restore_50_slot_cache',
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(schedule),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 execution=dict(model=args.model, schedule=list(schedule), use_cache=True, cache_slots=len(schedule)))
    audit['adapter_config'] = lm.model.adapter_config.to_dict()
    audit['execution'].update(final_norm_calls=1, primary_banks=224, stage1_banks=63, stage2_banks=63,
        reentry_stages=['stage1','stage2'], attention_calls_per_forward=50, ffn_calls_per_forward=50,
        stage1_prefix=52, stage2_prefix='audio52 plus Question',
        lora_merge=False, traversal='0..8;(9..17)x2;18;(19..27)x2;28..31')
    instance._s2_eval_model = args.model
    return instance, audit



def audit_inputs(instance, args, catalog):
    from samsone356m_adqa_eval.runtime import audit_inputs as native_text_audit
    from samsone356m_suffix_kv_eval.split import for_instance
    from samsone356m_adqa_eval.data import AdmissionError
    result = native_text_audit(instance, args, catalog)
    splits, errors = [], []
    for row in catalog:
        try:
            splits.append(dict(id=row['id'],row_index=row['row_index'],
                **for_instance(instance,row['prompt'],row['question'])))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1,id=row['id'],error=str(exc)))
    if errors:
        raise AdmissionError('question_options_split',errors)
    result.update(question_options_split=True,split_catalog_sha256=common.sha(splits),
        stage1_prefix_length=52,stage2_prefix='audio plus Question',
        stage2_prefix_min=min(x['prefix_length'] for x in splits),stage2_prefix_max=max(x['prefix_length'] for x in splits),
        training_decoder_reference_width_limit=1000)
    return result


def cache_reference(instance, prefix, mask, options_prefix_length):
    """Actual schema12 training forward vs50-slot prefill plus two increments."""
    import torch
    from samsone356m_s2_l10_18x2_l20_28x2_delta.recurrent import RecurrentDecoder
    lm=instance.model.text_model.model;reference=copy.copy(lm.model)
    reference.__class__=RecurrentDecoder;reference.config=copy.deepcopy(lm.config)
    reference.config.use_cache=False;reference.collect_diagnostics=False
    whole,whole_mask,past,error,tokens=prefix,mask,None,0.,[]
    try:
        with torch.inference_mode(),torch.autocast(device_type=instance.device.type,enabled=False):
            for step in range(3):
                actual=lm.model(inputs_embeds=prefix if step==0 else embed,attention_mask=whole_mask,
                    past_key_values=past,use_cache=True,options_prefix_length=options_prefix_length)
                past=actual.past_key_values
                full=reference(inputs_embeds=whole,attention_mask=whole_mask,use_cache=False,
                    options_prefix_length=options_prefix_length)
                got=lm.lm_head(actual.last_hidden_state[:,-1]);want=lm.lm_head(full.last_hidden_state[:,-1])
                torch.testing.assert_close(got,want,rtol=1e-4,atol=1e-4)
                if not torch.equal(got.argmax(-1),want.argmax(-1)):raise ValueError('dual-stage cache/source greedy token differs')
                past.audit(whole.shape[1]);error=max(error,float((got-want).abs().max()))
                token=got.argmax(-1);tokens.append(int(token.item()));embed=lm.get_input_embeddings()(token[:,None])
                whole=torch.cat((whole,embed),1);whole_mask=torch.cat((whole_mask,torch.ones_like(whole_mask[:,:1])),1)
        return dict(status='PASS',steps=3,reference='schema12_v2_training_RecurrentDecoder_no_cross_forward_cache',
            max_abs_logit_error=error,rtol=1e-4,atol=1e-4,argmax_equal=True,probe_ids=tokens,
            shared_immutable_parameters=True,cache_slots=50,stage1_prefix=52,options_prefix_length=options_prefix_length)
    finally:
        del reference


def generate(instance, paths, prompt, *, question=None, observers=True, verify_cache=False):
    import torch
    from samsone356m_suffix_kv_eval.split import for_instance
    description=for_instance(instance,prompt,question)
    lm = instance.model.text_model.model
    captured, handles, trace, ffns, norms = {}, [], [], [], []
    metadata = dict(audio=[], audio_backend=dict(audio.BACKEND), checked_forwards=0, audio_encoder_calls=0,
        physical_layers=32, logical_layers=50, attention_calls_per_forward=50, ffn_calls_per_forward=50, cache_slots=50)
    original_generate = lm.generate
    had_override = 'generate' in lm.__dict__
    old_override = lm.__dict__.get('generate')

    def mono_input(_module, values):
        metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]),
                                      resampled_samples=int(values[0].shape[-1])))

    def crop_output(_module, _values, output):
        metadata['audio'][-1]['processed_waveform'] = tensor_fingerprint(output[0])

    def features(_module, _values, output):
        metadata['audio'][-1]['features'] = {key: tensor_fingerprint(value) for key, value in output.items()}

    def encoder(_module, _values, output):
        metadata['audio_encoder_calls'] += 1
        if output[0].shape[1:] != (50, 384) or not torch.isfinite(output[0]).all():
            raise ValueError('native encoder did not return finite 50x384 audio tokens')

    def begin(_module, _values, kwargs):
        trace.clear()
        ffns.clear()
        norms.clear()
        if kwargs.get('use_cache', lm.config.use_cache) is False:
            raise ValueError('native generation unexpectedly disabled cache')

    def finish(_module, _values, output):
        expected=[(i,bank) for i,bank,_ in registry.BLOCK_SCHEDULE]
        if trace != expected or ffns != expected or len(norms) != 1 or not torch.isfinite(output.logits[:, -1, :]).all():
            raise ValueError(f'invalid native LM trajectory/logits: {trace}')
        if output.logits.dtype != instance.dtype:
            raise ValueError(f'LM logits dtype differs: {output.logits.dtype}')
        lm.model.verify_execution()
        cache=output.past_key_values
        if cache is None or len(cache)!=50 or len({cache.get_seq_length(i) for i in range(50)})!=1:
            raise ValueError('dual-stage generation requires50 equally long effective KV histories')
        metadata['checked_forwards'] += 1

    def capture(**kwargs):
        prefix = kwargs['inputs_embeds']
        if prefix.dtype != instance.dtype or not torch.isfinite(prefix).all():
            raise ValueError('native prefix has invalid dtype/values')
        captured['prefix'] = tensor_fingerprint(prefix)
        captured['prefix_attention_mask'] = kwargs['attention_mask'][0].cpu().tolist()
        if verify_cache:
            captured['cache_reference'] = cache_reference(instance, prefix, kwargs['attention_mask'], description['prefix_length'])
        from .decoder import DualStageCache
        if prefix.shape[1]!=description['full_prompt_length']:
            raise ValueError('public native prefix differs from whole-prompt boundary')
        output = original_generate(**kwargs, past_key_values=DualStageCache(description['prefix_length']))
        captured['generated_token_ids'] = output[0].detach().cpu().tolist()
        return output

    started = time.monotonic()
    lm.generate = capture
    try:
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono_input),
                        instance.crop_or_pad.register_forward_hook(crop_output),
                        instance.feature_extractor.register_forward_hook(features),
                        instance.model.audio_encoder.register_forward_hook(encoder),
                        lm.register_forward_pre_hook(begin, with_kwargs=True),
                        lm.register_forward_hook(finish),
                        lm.model.norm.register_forward_hook(lambda *_:norms.append(1))]
            for index, layer in enumerate(lm.model.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(lambda m, _v, i=index: trace.append((i,m.q_proj.active_bank))))
                handles.append(layer.mlp.register_forward_pre_hook(lambda m, _v, i=index: ffns.append((i,m.gate_proj.active_bank))))
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            text = instance(audio=paths, prompt=prompt)
    finally:
        if had_override:
            lm.generate = old_override
        else:
            del lm.generate
        for handle in handles:
            handle.remove()
    ids = captured['generated_token_ids']
    mapped = [instance.model.text_model.tokens_map[i] for i in ids]
    decoded = instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=True)
    if decoded.strip() != text:
        raise ValueError('public API output differs from the native decoded token IDs')
    if not 1 <= len(ids) <= 100 or (0 in ids and ids.index(0) != len(ids)-1) or (ids[-1] != 0 and len(ids) != 100):
        raise ValueError('generation violates native max100/EOS stopping')
    if observers and (metadata['audio_encoder_calls'] != 1 or metadata['checked_forwards'] != len(ids)):
        raise ValueError('unexpected audio encoder/LM generation call counts')
    normalized = instance._normalise_prompt(prompt) + ' answer: '
    tokens = instance._tokenize(normalized)
    captured.update(generated_original_token_ids=mapped, generated_text=text,
                    generated_text_before_strip=decoded,
                    generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=False),
                    prompt_normalized=normalized, prompt_token_ids=tokens['input_ids'][0].cpu().tolist(),
                    stop_reason='eos_token' if ids and ids[-1] == 0 else 'max_new_tokens',
                    generation_seconds=time.monotonic()-started, question_options_split=description, **metadata)
    return captured
