"""Independent per-pass LoRA and shared zero-initialized suffix reentry."""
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
    loop_rank: int = 8
    loop_alpha: float = 16.
    loop_dropout: float = .05
    norm_eps: float = 1e-5
    passes: int = 3
    bidirectional_options: bool = False

    def __post_init__(self):
        if (any(type(r) is not int or r <= 0 for r in (self.primary_rank, self.loop_rank))
                or self.primary_alpha <= 0 or self.loop_alpha <= 0 or self.norm_eps != 1e-5
                or any(not 0 <= p < 1 for p in (self.primary_dropout, self.loop_dropout))
                or self.passes != 3 or self.bidirectional_options):
            raise ValueError("invalid suffix recurrence config; this recipe is causal T3")

    def to_dict(self):
        return asdict(self)


class LoRABank(nn.Module):
    def __init__(self, inputs, outputs, rank, alpha, dropout):
        super().__init__()
        self.lora_a = nn.Parameter(torch.empty(rank, inputs))
        self.lora_b = nn.Parameter(torch.zeros(outputs, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank

    def forward(self, x):
        return F.linear(F.linear(self.dropout(x), self.lora_a), self.lora_b) * self.scale


class MultiLoRALinear(nn.Module):
    def __init__(self, base, cfg, loop=False):
        super().__init__()
        if not isinstance(base, nn.Linear) or any(p.requires_grad for p in base.parameters()):
            raise ValueError("requires a frozen native Linear")
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        args = (self.in_features, self.out_features)
        self.banks = nn.ModuleDict({"primary": LoRABank(*args, cfg.primary_rank, cfg.primary_alpha, cfg.primary_dropout)})
        if loop:
            for name in ("loop_t2", "loop_t3"):
                self.banks[name] = LoRABank(*args, cfg.loop_rank, cfg.loop_alpha, cfg.loop_dropout)
        self.active_bank = "primary"

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        return y if self.active_bank is None else y + self.banks[self.active_bank](x)


LORA_TARGETS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
                ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


@contextmanager
def lora_context(layer, bank):
    modules = [m for m in layer.modules() if isinstance(m, MultiLoRALinear)]
    previous = [m.active_bank for m in modules]
    try:
        for m in modules:
            if bank is not None and bank not in m.banks:
                raise ValueError("missing requested LoRA bank")
            m.active_bank = bank
        yield
    finally:
        for m, old in zip(modules, previous):
            m.active_bank = old


class SuffixAdapters(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=cfg.norm_eps)
        self.reentry = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.reentry.weight)
        self.step_embeddings = nn.Parameter(torch.zeros(2, 1, 1, width))
        self.exit_alpha = nn.Parameter(torch.zeros(1, 1, width))

    def enter(self, x, step):
        if step not in (2, 3):
            raise ValueError("reentry is only defined for steps 2 and 3")
        return x + self.reentry(self.norm(x)) + self.step_embeddings[step - 2]

    def merge(self, first, final):
        return first + self.exit_alpha * (final - first)


def expected_parameters(hidden=960, intermediate=2560, kv_width=320, cfg=AdapterConfig()):
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width), (hidden, hidden),
            (hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    unit = sum(i + o for i, o in dims)
    return {"primary_lora": 32 * cfg.primary_rank * unit,
            "loop_lora": 2 * 11 * cfg.loop_rank * unit,
            "reentry_norm_steps_gate": hidden * hidden + 4 * hidden}
