"""SPRI-4 native-width FFN replacement and padding-aware router objectives."""
from __future__ import annotations

import copy
import torch
from torch import nn


def residual_weights(weight, seed):
    x = weight.detach().cpu().double()
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    target = float(weight.detach().float().norm())*1e-3
    result, report = [], []
    for group, indices in enumerate(torch.tensor_split(torch.arange(len(s)), 2)):
        residual = (u[:, indices]*s[indices]) @ vh[indices]
        residual *= target/(float(residual.norm())+1e-12)
        for slot in range(2):
            noise = torch.randn(x.shape, dtype=torch.float64,
                                generator=torch.Generator().manual_seed(seed+2*group+slot))*1e-5
            out = (residual+noise).to(weight)
            result.append(out)
            report.append({"group": group, "singular_indices": [int(indices[0]), int(indices[-1])+1],
                           "scaled_residual_fro": float(residual.norm()), "noise_fro": float(noise.norm()),
                           "actual_down_fro": float(out.norm()), "dense_fro": float(weight.detach().norm())})
    return result, report


class SPRIMoE(nn.Module):
    def __init__(self, dense, layer_index, *, initialize=True):
        super().__init__()
        self.shared_experts = copy.deepcopy(dense)
        self.experts = nn.ModuleList([copy.deepcopy(dense) for _ in range(4)])
        self.router = nn.Linear(dense.gate_proj.in_features, 4, bias=False, device=dense.down_proj.weight.device,
                                dtype=dense.down_proj.weight.dtype)
        self.initialization_report = []
        if initialize:
            values, self.initialization_report = residual_weights(dense.down_proj.weight, 1234+layer_index*100)
            with torch.no_grad():
                for expert, value in zip(self.experts, values):
                    expert.down_proj.weight.copy_(value)
                noise = torch.randn(self.router.weight.shape, generator=torch.Generator().manual_seed(1234+layer_index),
                                    dtype=torch.float32)*1e-3
                self.router.weight.copy_(noise.to(self.router.weight))
        self.valid_mask = None
        self.last = None

    def forward(self, hidden):
        if self.valid_mask is None or self.valid_mask.shape != hidden.shape[:2]:
            raise ValueError("MoE requires native full effective attention mask, never labels mask")
        flat = hidden.reshape(-1, hidden.shape[-1])
        valid = self.valid_mask.reshape(-1).bool()
        ids = valid.nonzero(as_tuple=True)[0]
        x = flat[ids]
        logits = self.router(x)
        probabilities = logits.softmax(-1)
        weights, top = probabilities.topk(2, dim=-1, sorted=False)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-20)
        counts = torch.bincount(top.reshape(-1), minlength=4)
        n = x.shape[0]
        if n:
            with torch.no_grad():
                lb = 4*((counts.float()/(2*n))*probabilities.detach().mean(0)).sum()
                z = logits.detach().logsumexp(-1).square().mean()
            entropy_sum = -(probabilities*probabilities.clamp_min(1e-20).log()).sum().detach()
        else:
            lb = z = logits.detach().sum()*0.
            entropy_sum = logits.detach().sum()*0.
        routed = torch.zeros_like(x)
        # Even a physical dummy rank with zero valid tokens needs router hooks.
        dummy = logits.sum()*0.
        dummy_input = flat[:1].detach()*0.
        for e, expert in enumerate(self.experts):
            token, slot = torch.where(top == e)
            if token.numel():
                routed = routed.index_add(0, token, expert(x[token])*weights[token, slot, None])
            elif self.training and torch.is_grad_enabled():
                dummy = dummy + expert(dummy_input).sum()*0.
        output = torch.zeros_like(flat).index_add(0, ids, routed).reshape_as(hidden)
        shared = self.shared_experts(hidden)
        output = shared + output + dummy
        self.last = {"lb": lb, "z": z, "counts": counts.detach(),
                     "tokens": counts.new_tensor(n), "entropy_sum": entropy_sum, "top": top.detach(),
                     "logit_span_sum": (logits.detach().amax(-1)-logits.detach().amin(-1)).double().sum(),
                     "logit_min": logits.detach().amin() if n else logits.new_tensor(float('inf')),
                     "logit_max": logits.detach().amax() if n else logits.new_tensor(float('-inf'))}
        if getattr(self, 'collect_diagnostics', False):
            self.last['branch_squares'] = torch.stack((routed.detach().double().square().sum(),
                shared.detach().reshape_as(flat)[valid].double().square().sum()))
        return output


def replace_ffns(audio_lm, *, initialize=True):
    layers = audio_lm.text_model.model.model.layers
    if len(layers) != 30:
        raise ValueError("native 30 physical layers required")
    reports = {}
    for index in range(5, 25):
        dense = layers[index].mlp
        moe = SPRIMoE(dense, index, initialize=initialize)
        reports[f"L{index+1}"] = {"experts": moe.initialization_report}
        if initialize:
            with torch.no_grad():
                x = torch.randn(1, 16, dense.gate_proj.in_features,
                                generator=torch.Generator().manual_seed(1234+index)).to(dense.down_proj.weight)
                moe.valid_mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
                expected, actual = dense(x), moe(x)
                reports[f"L{index+1}"]["probe"] = {
                    "max_absolute_error": float((actual-expected).abs().max()),
                    "relative_output_l2": float((actual-expected).norm()/expected.norm().clamp_min(1e-12))}
                moe.last = moe.valid_mask = None
        layers[index].mlp = moe
    return reports
