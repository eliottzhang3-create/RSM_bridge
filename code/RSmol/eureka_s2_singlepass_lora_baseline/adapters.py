"""Standard seven-target primary LoRA; original linear weights stay frozen."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdapterConfig:
    rank: int = 16
    alpha: float = 32.
    dropout: float = 0.
    passes: int = 1
    initialization: str = 'kaiming_A_zero_B_cpu_order_v1'

    def __post_init__(self):
        if (type(self.rank) is not int or self.rank <= 0 or not math.isfinite(self.alpha)
                or self.alpha <= 0 or self.dropout != 0. or self.passes != 1
                or self.initialization != 'kaiming_A_zero_B_cpu_order_v1'):
            raise ValueError('invalid single-pass LoRA configuration')

    def to_dict(self):
        return asdict(self)


class PrimaryLoRALinear(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        if not isinstance(base, nn.Linear) or any(p.requires_grad for p in base.parameters()):
            raise ValueError('LoRA requires an original frozen Linear')
        self.base, self.cfg = base, cfg
        self.in_features, self.out_features = base.in_features, base.out_features
        # CPU initialization gives CPU admission and every GPU rank the same A.
        # Meta inventory allocates no storage and consumes no real RNG draws.
        init_device = 'meta' if base.weight.device.type == 'meta' else 'cpu'
        a = torch.empty(cfg.rank, self.in_features, dtype=torch.float32, device=init_device)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        b = torch.zeros(self.out_features, cfg.rank, dtype=torch.float32, device=init_device)
        self.lora_a = nn.Parameter(a.to(base.weight.device))
        self.lora_b = nn.Parameter(b.to(base.weight.device))
        self.dropout = nn.Dropout(cfg.dropout)
        self.scale = cfg.alpha / cfg.rank
        self.enabled = True

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = F.linear(F.linear(self.dropout(x.to(self.lora_a.dtype)), self.lora_a), self.lora_b)
        return y + (delta * self.scale).to(y.dtype)


LORA_TARGETS = (('self_attn', 'q_proj'), ('self_attn', 'k_proj'), ('self_attn', 'v_proj'),
                ('self_attn', 'o_proj'), ('mlp', 'gate_proj'), ('mlp', 'up_proj'), ('mlp', 'down_proj'))


@contextmanager
def lora_enabled(module, enabled):
    wrappers = [m for m in module.modules() if isinstance(m, PrimaryLoRALinear)]
    old = [m.enabled for m in wrappers]
    try:
        for m in wrappers:
            m.enabled = enabled
        yield
    finally:
        for m, value in zip(wrappers, old):
            m.enabled = value


def expected_parameters(hidden=2048, intermediate=6144, kv_width=1024, cfg=AdapterConfig()):
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width), (hidden, hidden),
            (hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    return dict(primary_lora=28 * cfg.rank * sum(i + o for i, o in dims))
