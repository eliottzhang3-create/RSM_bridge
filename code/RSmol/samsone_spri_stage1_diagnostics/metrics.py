"""Observe actual expert outputs; never subtract shared from a rounded MoE sum."""
from __future__ import annotations

import math
import re
import torch


def distribution(x):
    x = x.double().flatten()
    if not x.numel():
        return dict(count=0, mean=None, min=None, max=None, p50=None, p95=None)
    if not bool(torch.isfinite(x).all()):
        raise ValueError('nonfinite diagnostic statistic')
    return dict(count=x.numel(), mean=float(x.mean()), min=float(x.min()), max=float(x.max()),
                p50=float(x.quantile(.5)), p95=float(x.quantile(.95)))


class Statistics:
    def __init__(self):
        self.values, self.assignments = [], []

    def add(self, routed, shared, logits, top):
        r, s, z = routed.detach().double(), shared.detach().double(), logits.detach().double()
        p = z.softmax(-1)
        # Entropy uses all four probabilities, before selecting/renormalizing Top-2.
        h = -(p * p.clamp_min(1e-300).log()).sum(-1)
        self.values.append(torch.stack((r.norm(dim=-1), s.norm(dim=-1), z.min(-1).values,
                                        z.max(-1).values, h, p.max(-1).values), -1).cpu())
        self.assignments.append(top.detach().cpu())

    def report(self):
        x, top = torch.cat(self.values), torch.cat(self.assignments)
        r, s, lo, hi, entropy, confidence = x.unbind(-1)
        valid = s > 1e-12
        counts = torch.bincount(top.flatten(), minlength=4)
        return dict(tokens=len(x), routed_l2=distribution(r), shared_l2=distribution(s),
                    routed_over_shared_fro=float(r.norm()/s.norm()) if float(s.norm()) > 1e-12 else None,
                    routed_over_shared_per_token=distribution(r[valid]/s[valid]),
                    near_zero_shared_tokens=int((~valid).sum()),
                    router_logit_min=float(lo.min()), router_logit_max=float(hi.max()),
                    router_logit_spread=distribution(hi-lo), router_entropy=distribution(entropy),
                    router_entropy_normalized=distribution(entropy/math.log(4)),
                    router_max_probability=distribution(confidence), assignment_counts=counts.tolist(),
                    assignment_share=(counts.double()/(2*len(x))).tolist(),
                    token_selection_rate=(counts.double()/len(x)).tolist())


class BranchObserver:
    """Batch1 inference hooks, used inside the existing native MoE mask session.

    Collect selected expert outputs before the final addition. Detached scratch
    buffers do not modify outputs, parameters, routing, masks, RNG or KV caches.
    """
    def __init__(self, lm):
        from samsone_spri_stage1.moe import SPRIMoE
        self.moes = [(i, x.mlp) for i, x in enumerate(lm.model.layers) if isinstance(x.mlp, SPRIMoE)]
        if [i for i, _ in self.moes] != list(range(5, 25)):
            raise ValueError('exactly L6-25 SPRI layers required')
        self.handles, self.pending, self.stats, self.calls = [], {}, {}, {}
        self.answer_start = None

    def _begin(self, index, module, args):
        x = args[0]
        if x.ndim != 3 or x.shape[0] != 1 or module.valid_mask is None:
            raise ValueError('batch1 with native effective mask required')
        valid = module.valid_mask.flatten().bool()
        self.pending[index] = dict(valid=valid, q=x.shape[1], routed=None, shared=None,
                                   first=self.calls.get(index, 0) == 0)

    def _router(self, index, _module, _args, output):
        item = self.pending[index]
        if output.shape != (int(item['valid'].sum()), 4):
            raise ValueError('router validity differs')
        logits = output.detach()
        weights, top = logits.softmax(-1).topk(2, dim=-1, sorted=False)
        weights = weights/weights.sum(-1, keepdim=True).clamp_min(1e-20)
        item.update(logits=logits, top=top, weights=weights)

    def _expert(self, index, expert, _module, _args, output):
        item = self.pending[index]
        token, slot = torch.where(item['top'] == expert)
        if len(output) != len(token):
            raise ValueError('expert dispatch differs')
        if item['routed'] is None:
            item['routed'] = output.new_zeros((len(item['top']), output.shape[-1]))
        item['routed'].index_add_(0, token, output.detach()*item['weights'][token, slot, None])

    def _shared(self, index, _module, _args, output):
        item = self.pending[index]
        item['shared'] = output.detach().reshape(-1, output.shape[-1])[item['valid']]

    def _finish(self, index, _module, _args, output):
        item = self.pending.pop(index, None)
        if output is None or item is None:
            return
        r, s = item['routed'], item['shared']
        if r is None or s is None:
            raise ValueError('missing actual expert output')
        actual = output.detach().reshape(-1, output.shape[-1])[item['valid']]
        torch.testing.assert_close(actual, s+r, rtol=1e-5, atol=1e-6)
        positions = torch.arange(item['q'], device=actual.device)[item['valid']]
        scopes = {'all': torch.ones_like(positions, dtype=torch.bool)}
        if item['first']:
            scopes.update(audio=(positions >= 1) & (positions < 51),
                          sep=(positions == 0) | (positions == 51))
            end = self.answer_start if self.answer_start is not None else item['q']
            scopes['prompt'] = (positions >= 52) & (positions < end)
            if self.answer_start is not None:
                scopes['answer_input'] = positions >= end
                scopes['answer_prediction'] = (positions >= end-1) & (positions < item['q']-1)
            else:
                scopes['answer_prediction'] = positions == item['q']-1
        else:
            scopes['decode_input'] = torch.ones_like(positions, dtype=torch.bool)
            scopes['answer_prediction'] = scopes['decode_input']
        for scope, mask in scopes.items():
            if bool(mask.any()):
                stat = self.stats.setdefault(index, {}).setdefault(scope, Statistics())
                stat.add(r[mask], s[mask], item['logits'][mask], item['top'][mask])
        self.calls[index] = self.calls.get(index, 0)+1

    def __enter__(self):
        try:
            for index, moe in self.moes:
                self.handles.append(moe.register_forward_pre_hook(lambda m, a, i=index: self._begin(i, m, a)))
                self.handles.append(moe.router.register_forward_hook(lambda m, a, o, i=index: self._router(i, m, a, o)))
                self.handles.append(moe.shared_experts.register_forward_hook(lambda m, a, o, i=index: self._shared(i, m, a, o)))
                for expert, module in enumerate(moe.experts):
                    self.handles.append(module.register_forward_hook(lambda m, a, o, i=index, e=expert: self._expert(i, e, m, a, o)))
                self.handles.append(moe.register_forward_hook(lambda m, a, o, i=index: self._finish(i, m, a, o), always_call=True))
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.pending.clear()

    def report(self):
        if self.pending or sorted(self.stats) != list(range(5, 25)):
            raise ValueError('incomplete 20-layer observations')
        return {f'L{i+1}': dict(forward_calls=self.calls[i], scopes={k:v.report() for k,v in scopes.items()})
                for i, scopes in sorted(self.stats.items())}


WEIGHT = re.compile(r'^audio_lm\.text_model\.model\.model\.layers\.(\d+)\.mlp\.'
                    r'(router\.weight|experts\.(\d+)\.(down_proj|gate_proj|up_proj)\.weight|'
                    r'shared_experts\.(down_proj|gate_proj|up_proj)\.weight)$')


def weight_drift(trained, initial):
    rows, sums = [], {}
    for name, now in trained.items():
        match = WEIGHT.fullmatch(name)
        if not match or not 5 <= int(match[1]) < 25:
            continue
        if name not in initial or now.shape != initial[name].shape or now.dtype != initial[name].dtype:
            raise ValueError('initial tensor inventory differs: '+name)
        a, b = now.detach().cpu().double(), initial[name].detach().cpu().double()
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError('nonfinite weights: '+name)
        delta2, base2, now2 = float((a-b).square().sum()), float(b.square().sum()), float(a.square().sum())
        role = 'router' if match[2] == 'router.weight' else ('routed_'+match[4] if match[3] is not None else 'shared_'+match[5])
        values = sums.setdefault(role, [0., 0., 0.])
        for j, value in enumerate((delta2, base2, now2)):
            values[j] += value
        rows.append(dict(name=name, layer=int(match[1])+1, expert=int(match[3]) if match[3] is not None else None,
                         role=role, delta_l2=math.sqrt(delta2), initial_l2=math.sqrt(base2), trained_l2=math.sqrt(now2),
                         relative_l2=math.sqrt(delta2/base2) if base2 else None))
    if len(rows) != 320:
        raise ValueError(f'expected 320 router/routed/shared matrices; found {len(rows)}')
    return dict(definition='norm(W_checkpoint-W_actual_initial)/norm(W_actual_initial)', matrices=rows,
                aggregate={k:dict(delta_l2=math.sqrt(d), initial_l2=math.sqrt(b), trained_l2=math.sqrt(n),
                                  relative_l2=math.sqrt(d/b) if b else None) for k,(d,b,n) in sums.items()},
                zero_initial_norm_matrices=sum(x['initial_l2'] == 0 for x in rows))
