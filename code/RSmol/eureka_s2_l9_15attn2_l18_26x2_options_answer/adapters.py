"""Frozen base; primary LoRA is shared, pass2 adds one independent LoRA."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdapterConfig:
    primary_rank: int = 16
    primary_alpha: float = 32.
    primary_dropout: float = 0.
    outer_rank: int = 16
    outer_alpha: float = 32.
    outer_dropout: float = .05
    norm_eps: float = 1e-5
    gate2_init: float = -1.
    outer_passes: int = 2
    initialization: str = 'primary_matches_Eureka_baseline_extras_fork_cpu_v1'
    layout: str = 'L9_22_two_pass_audio_only_KV_primary_plus_pass2_v1'

    def __post_init__(self):
        if (any(type(r) is not int or r <= 0 for r in (self.primary_rank,self.outer_rank))
                or any(not math.isfinite(a) or a <= 0 for a in (self.primary_alpha,self.outer_alpha))
                or self.primary_dropout != 0. or self.outer_dropout != .05
                or self.norm_eps != 1e-5 or self.gate2_init != -1.
                or self.outer_passes != 2 or self.layout != 'L9_22_two_pass_audio_only_KV_primary_plus_pass2_v1'
                or self.initialization != 'primary_matches_Eureka_baseline_extras_fork_cpu_v1'):
            raise ValueError('invalid Eureka L9-22 audio-only KV configuration')

    def to_dict(self):
        return asdict(self)


class LoRABank(nn.Module):
    def __init__(self,inputs,outputs,rank,alpha,dropout,device):
        super().__init__()
        init_device = 'meta' if device.type == 'meta' else 'cpu'
        a = torch.empty(rank,inputs,dtype=torch.float32,device=init_device)
        nn.init.kaiming_uniform_(a,a=math.sqrt(5))
        self.lora_a = nn.Parameter(a.to(device))
        self.lora_b = nn.Parameter(torch.zeros(outputs,rank,dtype=torch.float32,device=device))
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha/rank

    def forward(self,x):
        return F.linear(F.linear(self.dropout(x.to(self.lora_a.dtype)),self.lora_a),self.lora_b)*self.scale


class MultiLoRALinear(nn.Module):
    def __init__(self,base,cfg):
        super().__init__()
        if not isinstance(base,nn.Linear) or any(p.requires_grad for p in base.parameters()):
            raise ValueError('requires an original frozen Linear')
        self.base = base
        self.in_features,self.out_features = base.in_features,base.out_features
        self.banks = nn.ModuleDict({'primary':LoRABank(self.in_features,self.out_features,
            cfg.primary_rank,cfg.primary_alpha,cfg.primary_dropout,base.weight.device)})
        self.active_bank = 'primary'

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def add_bank(self,name,rank,alpha,dropout):
        if name in self.banks:
            raise ValueError('refusing to reset a LoRA bank')
        self.banks[name] = LoRABank(self.in_features,self.out_features,rank,alpha,dropout,self.base.weight.device)

    def forward(self,x):
        y = self.base(x)
        if self.active_bank is None:return y
        # A tuple is an explicit additive bank set. Evaluate the frozen base
        # exactly once; shared primary is neither copied, detached nor frozen.
        names = (self.active_bank,) if isinstance(self.active_bank,str) else self.active_bank
        for name in names:y = y+self.banks[name](x).to(y.dtype)
        return y


LORA_TARGETS = (('self_attn','q_proj'),('self_attn','k_proj'),('self_attn','v_proj'),('self_attn','o_proj'),
                ('mlp','gate_proj'),('mlp','up_proj'),('mlp','down_proj'))


@contextmanager
def lora_context(module,bank):
    wrappers = [m for m in module.modules() if isinstance(m,MultiLoRALinear)]
    previous = [m.active_bank for m in wrappers]
    try:
        for m in wrappers:
            names = () if bank is None else (bank,) if isinstance(bank,str) else bank
            if (not isinstance(names,tuple) or len(names) != len(set(names))
                    or any(n not in m.banks for n in names)):
                raise ValueError(f'missing or duplicated LoRA banks: {bank}')
            m.active_bank = bank
        yield
    finally:
        for m,old in zip(wrappers,previous):
            m.active_bank = old


def accumulation_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


class HybridAdapters(nn.Module):
    def __init__(self,width,cfg,device):
        super().__init__()
        self.norm = nn.RMSNorm(width,eps=cfg.norm_eps,device=device,dtype=torch.float32)
        self.reentry = nn.Linear(width,width,bias=False,device=device,dtype=torch.float32)
        nn.init.eye_(self.reentry.weight)
        self.beta_logits = nn.ParameterDict({name:nn.Parameter(torch.full((1,1,width),value,device=device))
            for name,value in (('pass2',cfg.gate2_init),)})
        self.step_biases = nn.ParameterDict({name:nn.Parameter(torch.zeros(1,1,width,device=device))
            for name in ('pass2',)})

    def enter(self,u1,y1,bank):
        if bank not in self.beta_logits or u1.shape != y1.shape:
            raise ValueError('delta reentry requires token-aligned input and output')
        dtype = accumulation_dtype(u1)
        # Matmul uses the enclosing BF16 autocast; normalization/gates/residual
        # accumulate in FP32. FP64 is retained for independent formula tests.
        delta = y1.to(dtype)-u1.to(dtype)
        projected = self.reentry(delta.to(self.reentry.weight.dtype))
        with torch.autocast(u1.device.type,enabled=False):
            normalized = self.norm(projected.to(dtype))
            beta = self.beta_logits[bank].sigmoid()
            update = beta*normalized
            result = u1.to(dtype)+update+self.step_biases[bank]
        return result.to(u1.dtype),dict(delta=delta,projected=projected,normalized=normalized,beta=beta,update=update)


def expected_parameters(hidden=2048,intermediate=6144,kv_width=1024,cfg=AdapterConfig()):
    unit = 9*hidden+2*kv_width+3*intermediate
    return dict(primary_lora=28*cfg.primary_rank*unit,
        outer_lora=14*cfg.outer_rank*unit,
        reentry_norm_step_beta=hidden*hidden+3*hidden)
