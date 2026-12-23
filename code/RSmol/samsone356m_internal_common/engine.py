"""True R2 branch states, actual blocks/routers, compact regional geometry."""
import torch
from samsone356m_mesh_mmar_analysis.engine import Engine as NativeEngine, comparison_diagnostic
from samsone356m_mesh_mmar_analysis.metrics import decision
from samsone356m_mesh_second_loop.storage import decorate
from .configuration import REGIONS

CORE = tuple(range(13, 28))
CODA = tuple(range(28, 32))


def summary(value):
    value = value.detach().double().flatten()
    if not value.numel():
        return dict(n=0, mean=None, variance=None, min=None, p05=None, median=None, p95=None, max=None)
    if not bool(torch.isfinite(value).all()):
        raise ValueError('nonfinite diagnostic')
    q = torch.quantile(value, value.new_tensor([.05, .5, .95]))
    return dict(n=value.numel(), mean=float(value.mean()), variance=float(value.var(unbiased=False)),
                min=float(value.min()), p05=float(q[0]), median=float(q[1]), p95=float(q[2]), max=float(value.max()))


def vector_change(a, b, norm=None):
    a, b = a.detach(), b.detach()
    delta = b.double()-a.double()
    denominator = a.double().norm(dim=-1)
    valid = denominator > 1e-30
    cosine_valid = valid & (delta.norm(dim=-1) > 1e-30)
    cosine = (a.double()*delta).sum(-1)[cosine_valid]/(denominator*cosine_den(delta))[cosine_valid]
    result = dict(delta_norm=summary(delta.norm(dim=-1)), original_norm=summary(denominator),
                  relative_norm=summary(delta.norm(dim=-1)[valid]/denominator[valid]), zero_original=int((~valid).sum()),
                  delta_original_cosine=summary(cosine), undefined_cosine=int((~cosine_valid).sum()))
    if norm is not None:
        result['post_RMSNorm_distance'] = summary((norm(b).double()-norm(a).double()).norm(dim=-1))
    return result


def cosine_den(delta):
    return delta.norm(dim=-1)


def record(logits, row, d, order, kind, layers, logical):
    result = decorate(decision(logits, row, d['candidate_ids']), order)
    result['content_aligned_logits'] = [result['candidate_logits'][order.index(j)] for j in range(len(order))]
    result['trajectory'] = dict(branch_layers=list(layers), logical_blocks=logical, kind=kind,
                                final_norm_calls=1, full_sequence=True, cache_slots=0)
    return result


class Engine(NativeEngine):
    def __init__(self, instance, mesh=True):
        super().__init__(instance, 'mesh' if mesh else 'baseline')
        if mesh and (len(self.core.routers) != 6 or self.core.config.hidden_size <= 0):
            raise ValueError('R2 five-slot/six-router decoder required')

    def masks(self, d):
        out = {r: torch.tensor([v == r for v in d['fine_regions']], device=self.valid.device, dtype=torch.bool) for r in REGIONS}
        out['option_body'] = torch.tensor([i >= 0 for i in d['option_body_ids']], device=self.valid.device)
        out['option_label'] = torch.tensor([i >= 0 for i in d['option_label_ids']], device=self.valid.device)
        out['readout'] = torch.zeros(len(d['fine_regions']), device=self.valid.device, dtype=torch.bool)
        out['readout'][-1] = True
        return out

    def first(self, prefix):
        h = prefix*self.valid
        memory = torch.stack([h, *[torch.zeros_like(h) for _ in range(4)]], 1)
        pre = self.blocks(h, range(13))
        wp, rp = self.route('write_pre', pre), self.route('read_pre', pre)
        memory = self.write(memory, pre, wp)
        x1 = self.read(memory, rp)*self.valid
        u1 = self.blocks(x1, CORE)
        w0, r0 = self.route('write_0', x1), self.route('read_0', x1)
        m1 = self.write(memory, u1, w0)
        x2 = self.read(m1, r0)*self.valid
        w1, rf = self.route('write_1', x2), self.route('read_final', x2)
        early = self.read(m1, rf)*self.valid
        return dict(m1=m1, x2=x2, u1=u1, early=early, w1=w1, rf=rf,
                    values=[h, pre, u1], writes=[wp, w0],
                    routers=dict(write_pre=wp, read_pre=rp, write_0=w0, read_0=r0, write_1=w1, read_final=rf),
                    read_states=dict(X1=x1, X2=x2, Early=early))

    def second(self, state, injected=None, mask=None):
        entry = state['x2'] if injected is None else state['x2']+injected
        old = self.causal
        try:
            if mask is not None:
                self.causal = mask
            u2 = self.blocks(entry, CORE)
        finally:
            self.causal = old
        memory = self.write(state['m1'], u2, state['w1'])
        full = self.read(memory, state['rf'])*self.valid
        return full, u2

    def knockout(self, d, query, key):
        groups = self.masks(d)
        n = len(d['fine_regions'])
        causal = torch.ones(n, n, dtype=torch.bool, device=self.valid.device).tril()
        blocked = groups[query][:, None] & groups[key][None, :] & causal
        allowed = causal & ~blocked
        if not bool(blocked.any()) or not bool(allowed.any(-1).all()):
            raise ValueError('empty/disconnected attention knockout')
        mask = torch.zeros(1, 1, n, n, dtype=torch.float32, device=self.valid.device)
        mask.masked_fill_(~allowed[None, None], -torch.inf)
        return mask, dict(query=query, key=key, blocked_edges=int(blocked.sum()),
                          layers=list(range(14, 29)), loop=2, all_heads=True)

    def geometry(self, state, full, u2, d):
        masks = self.masks(d)
        routes, sources, changes = {}, {}, {}
        for name, weights in state['routers'].items():
            routes[name] = {}
            for region, selected in masks.items():
                w = weights[0, selected].double()
                n = w.shape[0]
                mean = w.mean(0) if n else None
                # Original-correct-view token probabilities are also saved,
                # allowing exact corpus-mean token JS to be computed offline.
                entropy = -(w*w.clamp_min(1e-300).log()).sum(-1)
                if n:
                    middle = (w+mean)/2
                    js = .5*((w*(w.clamp_min(1e-300).log()-middle.clamp_min(1e-300).log())).sum(-1)
                              +(mean*(mean.clamp_min(1e-300).log()-middle.clamp_min(1e-300).log())).sum(-1))
                else:
                    js = w.new_empty(0)
                routes[name][region] = dict(tokens=n, mean=mean.tolist() if n else None,
                    variance=w.var(0, unbiased=False).tolist() if n else None,
                    entropy=summary(entropy), local_mean_JS=summary(js),
                    argmax_counts=torch.bincount(w.argmax(-1), minlength=5).tolist() if n else [0]*5,
                    weight_histogram=[torch.histc(w[:, b].float(), bins=20, min=0, max=1).long().cpu().tolist() for b in range(5)],
                    quantiles=torch.quantile(w, w.new_tensor([.05, .25, .5, .75, .95]), dim=0).tolist() if n else None)
        values = state['values']+[u2]
        writes = state['writes']+[state['w1']]
        reads = dict(X1=state['routers']['read_pre'], X2=state['routers']['read_0'], Early=state['rf'], Full=state['rf'])
        until = dict(X1=1, X2=2, Early=2, Full=3)
        reconstruction = {}
        for name, read in reads.items():
            terms = [read[:, :, 0, None]*values[0]]
            coefficients = [read[:, :, 0]]
            for i in range(until[name]):
                alpha = (writes[i]*read).sum(-1)
                coefficients.append(alpha)
                terms.append(alpha[:, :, None]*values[i+1])
            actual = full if name == 'Full' else state['read_states'][name]
            reconstruction[name] = comparison_diagnostic(sum(terms), actual)
            sources[name] = {}
            for region, selected in masks.items():
                sources[name][region] = {label: dict(alpha=summary(alpha[0, selected]),
                    weighted_norm=summary(term[0, selected].double().norm(dim=-1)),
                    raw_norm=summary(value[0, selected].double().norm(dim=-1)))
                    for label, alpha, term, value in zip(('embedding', 'prelude', 'core1', 'core2'), coefficients, terms, values)}
        for region, selected in masks.items():
            changes[region] = vector_change(state['early'][:, selected], full[:, selected], self.core.layers[28].input_layernorm)
        points = sorted({0, 51, len(d['fine_regions'])-1, *[i for i in d['candidate_body_ends'] if i >= 0]})
        return dict(routers=routes, sources=sources, source_reconstruction=reconstruction,
                    second_increment=changes, RMSNorm=dict(layer=29, eps=float(self.core.layers[28].input_layernorm.variance_epsilon)),
                    region_positions={k: v.nonzero().flatten().cpu().tolist() for k, v in masks.items()},
                    selected_positions={str(i): dict(token=d['token_text'][i], region=d['fine_regions'][i],
                        routers={k: v[0, i].cpu().tolist() for k, v in state['routers'].items()}) for i in points},
                    increment_identity=comparison_diagnostic(full-state['early'],
                        (state['w1']*state['rf']).sum(-1)[:, :, None]*u2))

    def reference_check(self, normal, prefix, mask, candidate_ids, **context):
        result = self.lm(inputs_embeds=prefix, attention_mask=mask, use_cache=False, logits_to_keep=1, **context)
        if result.past_key_values is not None:
            raise ValueError('native reference returned KV cache')
        expected = result.logits[0, -1]
        return dict(comparison_diagnostic(normal, expected),
                    argmax_equal=int(normal.argmax()) == int(expected.argmax()),
                    candidate_argmax_equal=int(normal[candidate_ids].argmax()) == int(expected[candidate_ids].argmax()))
