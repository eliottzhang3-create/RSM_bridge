"""Per-pass LoRA, shared identity delta projection, two sigmoid reentry gates."""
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
    reentry_mode: str = "input_plus_gated_projected_normalized_output_minus_input"
    reentry_init: str = "identity"
    beta_logit_init: float = 0.
    exit_mode: str = "third_full_sequence_direct"

    def __post_init__(self):
        if (any(type(r) is not int or r <= 0 for r in (self.primary_rank, self.loop_rank))
                or self.primary_alpha <= 0 or self.loop_alpha <= 0 or self.norm_eps != 1e-5
                or any(not 0 <= p < 1 for p in (self.primary_dropout, self.loop_dropout))
                or self.passes != 3 or self.bidirectional_options
                or self.reentry_mode != "input_plus_gated_projected_normalized_output_minus_input"
                or self.reentry_init != "identity" or self.beta_logit_init != 0.
                or self.exit_mode != "third_full_sequence_direct"):
            raise ValueError("invalid full-sequence recurrence config; this recipe is causal T3")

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


class FullSequenceAdapters(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=cfg.norm_eps)
        self.reentry = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.reentry.weight)
        self.step_embeddings = nn.Parameter(torch.zeros(2, 1, 1, width))
        self.beta_logits = nn.Parameter(torch.full((2, 1, 1, width), cfg.beta_logit_init))

    def enter(self, previous_input, previous_output, step, *, return_parts=False):
        if step not in (2, 3):
            raise ValueError("reentry is only defined for steps 2 and 3")
        if previous_input.shape != previous_output.shape:
            raise ValueError("previous pass input/output must be token-aligned")
        delta = previous_output - previous_input
        projected = self.reentry(delta)
        normalized = self.norm(projected)
        beta = torch.sigmoid(self.beta_logits[step - 2])
        update = beta * normalized
        result = previous_input + update + self.step_embeddings[step - 2]
        if return_parts:
            return result, dict(delta=delta, projected=projected, normalized=normalized,
                                beta=beta, update=update)
        return result


def expected_parameters(hidden=960, intermediate=2560, kv_width=320, cfg=AdapterConfig()):
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width), (hidden, hidden),
            (hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    unit = sum(i + o for i, o in dims)
    return {"primary_lora": 32 * cfg.primary_rank * unit,
            "loop_lora": 2 * 11 * cfg.loop_rank * unit,
            "reentry_norm_steps_gates": hidden * hidden + 5 * hidden}
