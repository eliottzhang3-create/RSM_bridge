"""Current-query MoE masks and full logical50/native30 KV generation checks."""
from contextlib import contextmanager
from samsone_stage1 import common
from . import registry
from .restoration import construct, checkpoint_contract, restore_state


class MaskBridge:
    """Supply query-only MoE validity while native attention keeps all history."""
    def __init__(self, lm):
        from .moe import SPRIMoE
        from .recurrent import RecurrentDecoder
        self.lm, self.decoder, self.handles, self.records = lm, lm.model, [], []
        self.loop = isinstance(self.decoder,RecurrentDecoder)
        self.spec = registry.MODELS['loop' if self.loop else 'nonloop']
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
        if past is not None and p and (len(past) != self.spec['slots'] or any(past.get_seq_length(i) != p for i in range(self.spec['slots']))):
            raise ValueError('full logical KV history lengths differ')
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
            if self.pending is None or self.trace != list(range(5,25))*(2 if self.loop else 1):
                raise ValueError('actual MoE call trajectory differs')
            if self.loop and (self.decoder.last_trace != self.spec['trace'] or self.decoder.gate_override is not None):
                raise ValueError('actual logical50 trajectory or learned loop gate changed')
            if self.pending['use_cache']:
                cache = output.past_key_values
                total = self.pending['past_tokens']+self.pending['query_tokens']
                if cache is None or len(cache) != self.spec['slots'] or any(cache.get_seq_length(i) != total for i in range(self.spec['slots'])):
                    raise ValueError('full logical KV lengths differ')
                keys = [cache[i][0] for i in range(self.spec["slots"])]
                values = [cache[i][1] for i in range(self.spec["slots"])]
                if any(k.dtype != torch.float32 for k in keys+values) or len({k.data_ptr() for k in keys}) != self.spec['slots'] or len({v.data_ptr() for v in values}) != self.spec['slots']:
                    raise ValueError('native KV precision/independence differs')
            self.records.append(dict(self.pending,moe_calls=self.spec['moe_calls'],logical_layers=self.spec['slots'],
                layer_trace=self.spec['trace'],cache_slots=self.spec['slots'] if self.pending['use_cache'] else 0))
        finally:
            self.pending = None
            if self.loop: self.decoder.clear_records()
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
        if self.loop: self.decoder.clear_records()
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
    from samsone_spri_loop_sft.model import _probe_logits_close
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
    return dict(status='PASS', reference='same_trained_SFT_weights_full_recompute_no_cache', steps=3, argmax_equal=True,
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
            from .generation import generate as public_generate
            result = public_generate(instance, paths, prompt, observers=observers)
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
