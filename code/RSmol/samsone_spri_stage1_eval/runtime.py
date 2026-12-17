"""Model-only schema42 restoration and native30 FP32 MoE cached generation."""
import copy
from contextlib import contextmanager
from samsone_stage1 import common
from samsone_stage1 import runtime as native
from samsone_stage1.runtime import tensor_fingerprint
from . import registry


def checkpoint_contract(saved, model=registry.KEY, step=11543):
    from samsone_spri_stage1 import contract as training
    if not isinstance(saved, dict) or model != registry.KEY or step not in registry.STEPS:
        raise ValueError('unregistered SPRI checkpoint')
    c = saved.get('contract', {})
    g = training.geometry(training.EXPECTED_ROWS)
    if (not isinstance(c, dict) or saved.get('schema_version') != 42
            or saved.get('route') != registry.ROUTE or type(saved.get('total_step')) is not int
            or saved['total_step'] != step or saved.get('cursor') != [1, 0]
            or saved.get('epochs') != 1 or saved.get('stage') != 'B'
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler', 'missing') is not None or c.get('recipe') != training.RECIPE
            or c.get('geometry') != g or g['total_steps'] != step
            or saved.get('scheduler') != dict(completed_updates=step, next_lrs=training.lrs_at(step, g))
            or c.get('execution', {}).get('kind', 'formal') != 'formal'):
        raise ValueError('expected schema42 SPRI full-v4 step11543/cursor[1,0]/1epoch FP32 recipe')
    if saved.get('contract_sha256') != training.digest(c):
        raise ValueError('training contract checksum differs')
    if type(c.get('context_limit')) is not int or c['context_limit'] <= 52:
        raise ValueError('training native context is missing')
    return dict(route=saved['route'], schema_version=42, step=step, cursor=[1, 0], geometry=g,
                training_data_format=c['recipe']['training_data_format'],
                training_code_recorded=c.get('code'), training_contract_sha_recorded=saved['contract_sha256'],
                training_dataset_seal_recorded=c.get('dataset_seal'), training_sha_gate=False,
                training_dataset_checked=False, optimizer_restored=False, rng_restored=False,
                inference_rescaling=False, training_loss_executed=False)


def restore_state(audio_lm, saved, model=registry.KEY):
    import torch
    from samsone_spri_stage1.contract import PEAKS, digest
    from samsone_spri_stage1.model import trainable_name, parameter_role
    state = saved.get('state_dict')
    if model != registry.KEY or not isinstance(state, dict) or not state or not all(k.startswith('audio_lm.') for k in state):
        raise ValueError('complete audio_lm.* SPRI state required')
    stripped = {k.removeprefix('audio_lm.'): v for k, v in state.items()}
    current = audio_lm.state_dict()
    if set(stripped) != set(current):
        raise ValueError('model state inventory differs')
    frozen = {}
    for name, value in stripped.items():
        target = current[name]
        if (not torch.is_tensor(value) or value.shape != target.shape or value.dtype != target.dtype
                or value.is_floating_point() and value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise ValueError('model tensor shape/dtype/finite differs: '+name)
        if not trainable_name('audio_lm.'+name):
            if not torch.equal(value, target):
                raise ValueError('frozen original state changed: '+name)
            frozen['audio_lm.'+name] = tensor_fingerprint(value)
    if saved.get('frozen_sha256') != digest(frozen):
        raise ValueError('frozen checkpoint checksum differs')
    groups = {role: [] for role in PEAKS}
    for name, param in audio_lm.named_parameters():
        name = 'audio_lm.'+name
        if trainable_name(name):
            groups[parameter_role(name, param)].append(dict(name=name, shape=list(param.shape), dtype=str(param.dtype)))
    if saved.get('optimizer_inventory') != list(groups.values()):
        raise ValueError('named training parameter inventory differs')
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight',
               'text_model.embedding_layer.weight')
    if not all(torch.equal(stripped[aliases[0]], stripped[k]) for k in aliases):
        raise ValueError('tied embedding aliases conflict')
    audio_lm.load_state_dict(stripped, strict=True)
    if any(not torch.equal(v, stripped[n]) for n, v in audio_lm.state_dict().items()):
        raise ValueError('restored model values differ')
    if audio_lm.text_model.embedding_layer.weight is not audio_lm.text_model.model.lm_head.weight:
        raise ValueError('embedding/head Parameter tie lost')
    return dict(state_entries=len(stripped), strict_load=True, loaded_values_exact=True,
                frozen_original_state_verified=True, frozen_sha256=saved['frozen_sha256'], tied_weights=True,
                named_parameter_inventory_verified=True, optimizer_created=False)


def construct(args, device='cpu', dtype='float32'):
    import torch
    from samsone_spri_stage1.moe import replace_ffns
    if dtype != 'float32':
        raise ValueError('SPRI comparison requires FP32')
    baseline = copy.copy(args); baseline.checkpoint = args.initial_checkpoint
    before_initial = args.initial_checkpoint.stat()
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    after_initial = args.initial_checkpoint.stat()
    if (before_initial.st_size, before_initial.st_mtime_ns) != (after_initial.st_size, after_initial.st_mtime_ns):
        raise ValueError('original checkpoint changed during load')
    replace_ffns(instance.model, initialize=False)
    before = args.checkpoint.stat()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model, args.step)
    if saved['contract'].get('initialization', {}).get('sha256') != audit['checkpoint_sha256']:
        raise ValueError('training initialization differs from the supplied released Samsone134M')
    lm = instance.model.text_model.model
    if saved['contract']['context_limit'] != lm.config.max_position_embeddings:
        raise ValueError('native LM context differs from training')
    restored.update(restore_state(instance.model, saved))
    del saved
    trained_sha = common.file_sha(args.checkpoint)
    after = args.checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('trained checkpoint changed while loading/hashing')
    lm.config.use_cache = True; lm.generation_config.use_cache = True
    instance.device = torch.device(device); instance.dtype = torch.float32
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device); torch.cuda.manual_seed_all(1234)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    for module in instance.model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('complete inference model must be eval/frozen/FP32')
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=trained_sha,
                 initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=audit['checkpoint_sha256'],
                 source_dtypes=['torch.float32'], destination_dtype='float32', s2_restore=restored,
                 state_entries=restored['state_entries'], text_config=lm.config.to_dict(),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 implementation='isolated_schema42_SPRI4_native30_model_only_restore',
                 execution=dict(model=registry.KEY, checkpoint_step=args.step, physical_layers=30, cache_slots=30,
                                moe_layers=list(range(6, 26)), routed_experts=4, shared_experts=1, top_k=2,
                                use_cache=True, inference_loss=False, svd_executed=False))
    return instance, audit


class MaskBridge:
    """Supply query-only MoE validity while native attention keeps all history."""
    def __init__(self, lm):
        from samsone_spri_stage1.moe import SPRIMoE
        self.lm, self.decoder, self.handles, self.records = lm, lm.model, [], []
        self.moes = [(i, layer.mlp) for i, layer in enumerate(self.decoder.layers) if isinstance(layer.mlp, SPRIMoE)]
        if len(self.decoder.layers) != 30 or [i for i, _ in self.moes] != list(range(5, 25)):
            raise ValueError('native30 and exactly L6-25 SPRI layers required')
        self.trace, self.pending = [], None

    def begin(self, _module, args, kw):
        import torch
        x = kw.get('inputs_embeds')
        if x is None:
            x = kw.get('input_ids', args[0] if args else None)
        mask, past = kw.get('attention_mask'), kw.get('past_key_values')
        if x is None or x.shape[0] != 1 or x.shape[1] <= 0:
            raise ValueError('native batch1 query required')
        q = x.shape[1]
        if past is not None and not hasattr(past, 'get_seq_length'):
            raise ValueError('native dynamic KV cache required')
        p = past.get_seq_length() if past is not None else 0
        cache = kw.get('use_cache', self.lm.config.use_cache)
        if not cache and p:
            raise ValueError('no-cache reference cannot receive historical KV')
        if (mask is None or mask.ndim != 2 or tuple(mask.shape) != (1, p+q)
                or not bool(mask.eq(1).all()) or p+q > self.lm.config.max_position_embeddings):
            raise ValueError('native complete batch1 attention mask/context differs')
        positions = kw.get('cache_position')
        if positions is not None and not torch.equal(positions, torch.arange(p, p+q, device=x.device)):
            raise ValueError('native cache positions differ')
        self.trace.clear()
        self.pending = dict(query_tokens=q, past_tokens=p, valid_query_tokens=q, use_cache=bool(cache))
        for _, moe in self.moes:
            moe.valid_mask = mask[:, -q:].bool()

    def moe_finish(self, index, moe):
        def observe(_module, _args, _out):
            if (self.pending is None or int(moe.last['tokens']) != self.pending['query_tokens']
                    or int(moe.last['counts'].sum()) != 2*self.pending['query_tokens']):
                raise ValueError('MoE query mask/routing count differs')
            self.trace.append(index)
        return observe

    def finish(self, _module, _args, _kw, output):
        import torch
        try:
            if output is None:
                return
            if self.pending is None or self.trace != list(range(5, 25)):
                raise ValueError('20-layer MoE execution trace differs')
            if self.pending['use_cache']:
                cache = output.past_key_values
                total = self.pending['past_tokens']+self.pending['query_tokens']
                if cache is None or len(cache) != 30 or any(cache.get_seq_length(i) != total for i in range(30)):
                    raise ValueError('30 native KV lengths differ')
                keys = [cache[i][0] for i in range(30)]
                if any(k.dtype != torch.float32 for k in keys) or len({k.data_ptr() for k in keys}) != 30:
                    raise ValueError('native KV precision/independence differs')
            self.records.append(dict(self.pending, moe_calls=20, cache_slots=30 if self.pending['use_cache'] else 0))
        finally:
            self.pending = None
            for _, moe in self.moes:
                moe.valid_mask = moe.last = None

    def __enter__(self):
        if hasattr(self.decoder, '_spri_eval_bridge'):
            raise ValueError('MoE mask bridge already active')
        self.decoder._spri_eval_bridge = self
        self.handles.append(self.decoder.register_forward_pre_hook(self.begin, with_kwargs=True))
        self.handles.append(self.decoder.register_forward_hook(self.finish, with_kwargs=True, always_call=True))
        for i, moe in self.moes:
            self.handles.append(moe.register_forward_hook(self.moe_finish(i, moe)))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        for _, moe in self.moes:
            moe.valid_mask = moe.last = None
        self.pending = None
        del self.decoder._spri_eval_bridge


@contextmanager
def mask_session(lm):
    existing = getattr(lm.model, '_spri_eval_bridge', None)
    if existing is not None:
        yield existing
    else:
        with MaskBridge(lm) as bridge:
            yield bridge


def cache_reference(instance, prefix, mask):
    """Prefill and two increments vs the same trained native MoE without KV."""
    import torch
    from samsone_spri_stage1.model import _probe_logits_close
    lm = instance.model.text_model.model
    whole, whole_mask, past, errors, ids = prefix, mask, None, [], []
    with mask_session(lm), torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
        for step in range(3):
            query = prefix if step == 0 else next_embed
            cached = lm.model(inputs_embeds=query, attention_mask=whole_mask, past_key_values=past, use_cache=True)
            past = cached.past_key_values
            full = lm.model(inputs_embeds=whole, attention_mask=whole_mask, use_cache=False)
            a, b = lm.lm_head(cached.last_hidden_state[:, -1]), lm.lm_head(full.last_hidden_state[:, -1])
            errors.append(_probe_logits_close(a, b, check='MoE_cache_vs_full'))
            if not torch.equal(a.argmax(-1), b.argmax(-1)):
                raise ValueError('MoE cache/reference greedy token differs')
            token = a.argmax(-1); ids.append(int(token.item()))
            next_embed = lm.get_input_embeddings()(token[:, None])
            whole = torch.cat((whole, next_embed), 1)
            whole_mask = torch.cat((whole_mask, torch.ones_like(whole_mask[:, :1])), 1)
    return dict(status='PASS', reference='native30_trained_SPRI4_no_cache', steps=3, argmax_equal=True,
                max_abs_logit_error=max(e['max_absolute_error'] for e in errors),
                rtol=1e-4, atol=1e-4, comparisons=errors, probe_ids=ids)


def generate(instance, paths, prompt, *, observers=True, verify_cache=False):
    lm = instance.model.text_model.model
    original = lm.generate; had = 'generate' in lm.__dict__; old = lm.__dict__.get('generate')
    reference = {}
    with mask_session(lm) as bridge:
        def checked_generate(**kw):
            if kw['inputs_embeds'].shape[1]+100 > lm.config.max_position_embeddings:
                raise ValueError('prompt+100 exceeds native context; truncation forbidden')
            if verify_cache:
                reference.update(cache_reference(instance, kw['inputs_embeds'], kw['attention_mask']))
            bridge.records.clear()
            return original(**kw)
        lm.generate = checked_generate
        try:
            result = native.generate(instance, paths, prompt, observers=observers)
            result['moe_forwards'] = list(bridge.records)
            if len(bridge.records) != len(result['generated_token_ids']):
                raise ValueError('MoE forward/generation count differs')
            if verify_cache:
                result['cache_reference'] = reference
            return result
        finally:
            if had:
                lm.generate = old
            else:
                del lm.generate


def audit_inputs(instance, args, catalog):
    from samsone356m_adqa_eval.data import AdmissionError
    lengths, fingerprints, errors = [], [], []
    context = instance.model.text_model.model.config.max_position_embeddings
    for row in catalog:
        try:
            normalized = instance._normalise_prompt(row['prompt'])+' answer: '
            ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
            length = 52+len(ids)
            if not ids or 0 in ids or length+100 > context:
                raise ValueError('empty/EOS-containing prompt or prompt+100 exceeds native context; no truncation')
            lengths.append(length)
            fingerprints.append(dict(id=row['id'], prompt_normalized=normalized, prompt_token_ids=ids))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1, id=row['id'], error=str(exc)))
    if errors:
        raise AdmissionError('native_text', errors)
    return dict(status='PASS', rows=len(catalog), prompt_width_min=min(lengths), prompt_width_max=max(lengths),
                native_prompt_sha256=common.sha(fingerprints), gold_used=False, truncation=False,
                context_limit=context, max_new_tokens=100)
