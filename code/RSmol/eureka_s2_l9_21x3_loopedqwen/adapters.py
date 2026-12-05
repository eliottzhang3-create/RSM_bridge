"""Trainable PyTorch translation of LoopQwen gated_workspace (MIT, Jason Titus).

See LICENSE.LoopQwen and loopedqwen_sources.json for source fingerprints.
No modality branches, extra FFN, cross-attention, or audio-side projections.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdapterConfig:
    entry_rank: int = 128
    mixer_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.
    coda_lora_rank: int = 16
    coda_lora_layers: int = 12
    max_passes: int = 8
    t_max: int = 3
    norm_eps: float = 1e-5
    rms_match_eps: float = 1e-6

    def __post_init__(self):
        for x in (self.entry_rank, self.mixer_rank, self.lora_rank, self.coda_lora_rank,
                  self.coda_lora_layers, self.max_passes, self.t_max):
            if type(x) is not int or x <= 0:
                raise ValueError("positive integer adapter dimensions required")
        if not 2 <= self.t_max <= self.max_passes or self.lora_alpha <= 0:
            raise ValueError("invalid trained depth/rank scaling")

    @property
    def slots(self):
        return self.max_passes - 1

    @property
    def max_slot(self):
        return self.t_max - 2

    def to_dict(self):
        return asdict(self)


def slot(index, cfg):
    return max(0, min(int(index), cfg.slots - 1, cfg.max_slot))


class RMSNorm(nn.Module):
    def __init__(self, hidden, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))
        self.eps = eps

    def forward(self, x):
        x = x if x.dtype == torch.float64 else x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


def rms_match(src, ref, eps=1e-6):
    # Preserve the original sqrt + divide evaluation order and additive eps.
    src_rms = torch.sqrt(src.square().mean(-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(ref.square().mean(-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


class WorkspaceEntry(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.cfg = cfg
        rank = min(cfg.entry_rank, hidden)
        self.norm_s, self.norm_a = RMSNorm(hidden, cfg.norm_eps), RMSNorm(hidden, cfg.norm_eps)
        self.entry_a = nn.Parameter(torch.randn(rank, 2*hidden) / math.sqrt(2*hidden))
        self.entry_b = nn.Parameter(torch.randn(hidden, rank) * 1e-3)
        for name in ("g_state", "g_mix"):
            self.register_parameter(name+"_base", nn.Parameter(torch.zeros(hidden)))
            self.register_parameter(name+"_pass", nn.Parameter(torch.zeros(cfg.slots, hidden)))
            self.register_parameter(name+"_rem", nn.Parameter(torch.zeros(cfg.slots, hidden)))

    def effective(self, name, p_idx, rem_idx):
        return (getattr(self, name+"_base") + getattr(self, name+"_pass")[slot(p_idx, self.cfg)]
                + getattr(self, name+"_rem")[slot(rem_idx, self.cfg)])

    def forward(self, anchor, previous, p_idx, rem_idx):
        dtype = anchor.dtype
        anchor = anchor if dtype == torch.float64 else anchor.float()
        ns, na = self.norm_s(previous), self.norm_a(anchor)
        matched = rms_match(ns, anchor, self.cfg.rms_match_eps)
        delta = F.linear(F.linear(torch.cat((ns, na), -1), self.entry_a), self.entry_b)
        gs = self.effective("g_state", p_idx, rem_idx)
        gm = self.effective("g_mix", p_idx, rem_idx)
        return (anchor + torch.tanh(gs) * (matched - anchor) + gm * delta).to(dtype)


class CrossPassMixer(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.cfg = cfg
        rank = min(cfg.mixer_rank, hidden)
        self.norm = RMSNorm(hidden, cfg.norm_eps)
        self.mix_a = nn.Parameter(torch.randn(rank, hidden) / math.sqrt(hidden))
        self.mix_b = nn.Parameter(torch.randn(hidden, rank) * 1e-3)
        self.gamma = nn.Parameter(torch.zeros(hidden))
        self.delta_kappa = nn.Parameter(torch.zeros(hidden))
        for name in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
            self.register_parameter(name, nn.Parameter(torch.zeros(cfg.slots, hidden)))

    def effective(self, p_idx, rem_idx):
        pi, ri = slot(p_idx, self.cfg), slot(rem_idx, self.cfg)
        return (self.gamma + self.gamma_pass[pi] + self.gamma_rem[ri],
                self.delta_kappa + self.dkappa_pass[pi] + self.dkappa_rem[ri])

    def forward(self, x, previous_final, p_idx, rem_idx):
        dtype = x.dtype
        x = x if dtype == torch.float64 else x.float()
        delta = F.linear(F.linear(self.norm(previous_final), self.mix_a), self.mix_b)
        gamma, dkappa = self.effective(p_idx, rem_idx)
        return (x + dkappa*x + gamma*delta).to(dtype)


class LoRALinear(nn.Module):
    def __init__(self, base, rank, cfg, *, conditioned):
        super().__init__()
        if not isinstance(base, nn.Linear) or any(p.requires_grad for p in base.parameters()):
            raise ValueError("LoRA must wrap a frozen native Linear")
        self.base, self.cfg = base, cfg
        self.in_features, self.out_features = base.in_features, base.out_features
        self.rank = min(rank, self.in_features, self.out_features)
        self.scale = cfg.lora_alpha / self.rank
        self.lora_a = nn.Parameter(torch.randn(self.rank, self.in_features) / math.sqrt(self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank))
        self.conditioned = conditioned
        if conditioned:
            self.pass_delta = nn.Parameter(torch.zeros(cfg.slots, self.rank))
            self.rem_delta = nn.Parameter(torch.zeros(cfg.slots, self.rank))
        self._context = (False, None, None)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        active, p_idx, rem_idx = self._context
        if not active:
            return y
        h = F.linear(x.to(self.lora_a.dtype), self.lora_a)
        if self.conditioned:
            if p_idx is None or rem_idx is None:
                raise ValueError("active core LoRA requires explicit pass context")
            gate = 1. + self.pass_delta[slot(p_idx, self.cfg)] + self.rem_delta[slot(rem_idx, self.cfg)]
            h = h * gate
        delta = F.linear(h, self.lora_b) * self.scale
        return y + delta.to(y.dtype)


LORA_TARGETS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
                ("self_attn", "o_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


@contextmanager
def lora_context(layer, *, active, p_idx=None, rem_idx=None):
    # No activation recomputation is supported in this route. Each forward
    # creates tensor indexing operations with this call's integers; restore
    # context on exit to prevent T1/control/error paths leaking active LoRA.
    modules = [m for m in layer.modules() if isinstance(m, LoRALinear)]
    old = [m._context for m in modules]
    try:
        for m in modules:
            m._context = (active, p_idx, rem_idx)
        yield
    finally:
        for m, previous in zip(modules, old):
            m._context = previous


class LoopAdapters(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.workspace_entry = WorkspaceEntry(hidden, cfg)
        self.mixers = nn.ModuleList([CrossPassMixer(hidden, cfg) for _ in range(13)])


def expected_parameters(hidden=2048, intermediate=6144, kv_width=1024, cfg=AdapterConfig()):
    er, mr, k = min(cfg.entry_rank, hidden), min(cfg.mixer_rank, hidden), cfg.slots
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width),
            (hidden, hidden), (hidden, intermediate), (intermediate, hidden)]
    core_r = [min(cfg.lora_rank, x, y) for x, y in dims]
    coda_r = [min(cfg.coda_lora_rank, x, y) for x, y in dims]
    return {
        "workspace_entry": 3*hidden*er + 4*hidden + 4*k*hidden,
        "mixers13": 13*(2*hidden*mr + 3*hidden + 4*k*hidden),
        "core_lora_ab": 13*sum(r*(x+y) for r, (x,y) in zip(core_r, dims)),
        "core_lora_scales": 13*sum(2*k*r for r in core_r),
        "coda_lora_ab": min(cfg.coda_lora_layers, 7)*sum(r*(x+y) for r, (x,y) in zip(coda_r, dims)),
    }
