"""Two independent rank16 recurrent ranges and identity delta-reentry modules."""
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
    loop_rank: int = 16
    loop_alpha: float = 32.
    loop_dropout: float = .05
    reference_loop_rank: int = 8
    norm_eps: float = 1e-5
    passes_per_stage: int = 2
    beta_logit_init: float = 0.
    reentry_init: str = "identity"
    layout: str = "audio52_context_left_pad_after_colon_space_answer_right_pad"
    stages: tuple = ("stage1", "stage2")
    initialization_rng_policy: str = "primary_matches_delta_reference_extra_banks_fork_cpu_rng_v1"

    def __post_init__(self):
        if (any(type(r) is not int or r <= 0 for r in (self.primary_rank, self.loop_rank, self.reference_loop_rank))
                or self.loop_rank != self.primary_rank or self.loop_alpha != self.primary_alpha
                or self.primary_alpha <= 0 or self.primary_dropout != 0. or self.loop_dropout != .05
                or self.norm_eps != 1e-5 or self.passes_per_stage != 2
                or self.beta_logit_init != 0. or self.reentry_init != "identity"
                or self.stages != ("stage1", "stage2")
                or self.layout != "audio52_context_left_pad_after_colon_space_answer_right_pad"
                or self.initialization_rng_policy != "primary_matches_delta_reference_extra_banks_fork_cpu_rng_v1"):
            raise ValueError("invalid dual independent T2 stages")

    def to_dict(self):
        result = asdict(self)
        result["stages"] = list(self.stages)
        return result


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


def consume_reference_draw(shape):
    temporary = torch.empty(shape)
    nn.init.kaiming_uniform_(temporary, a=math.sqrt(5))


class MultiLoRALinear(nn.Module):
    def __init__(self, base, cfg, reference_core=False):
        super().__init__()
        if not isinstance(base, nn.Linear) or any(p.requires_grad for p in base.parameters()):
            raise ValueError("requires a frozen native Linear")
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.banks = nn.ModuleDict({"primary": LoRABank(self.in_features, self.out_features,
            cfg.primary_rank, cfg.primary_alpha, cfg.primary_dropout)})
        if reference_core:
            for _ in range(2):
                consume_reference_draw((cfg.reference_loop_rank, self.in_features))
        self.active_bank = "primary"

    def add_loop(self, name, cfg):
        if name in self.banks:
            raise ValueError("refusing to reset an installed loop bank")
        self.banks[name] = LoRABank(self.in_features, self.out_features,
                                   cfg.loop_rank, cfg.loop_alpha, cfg.loop_dropout)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.banks[self.active_bank](x)


LORA_TARGETS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
                ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


@contextmanager
def lora_context(layer, bank):
    modules = [m for m in layer.modules() if isinstance(m, MultiLoRALinear)]
    previous = [m.active_bank for m in modules]
    try:
        for module in modules:
            if bank not in module.banks:
                raise ValueError("missing requested independent stage LoRA")
            module.active_bank = bank
        yield
    finally:
        for module, old in zip(modules, previous):
            module.active_bank = old


class DeltaReentry(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=cfg.norm_eps)
        self.reentry = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.reentry.weight)
        self.step_embeddings = nn.Parameter(torch.zeros(1, 1, width))
        self.beta_logits = nn.Parameter(torch.full((1, 1, width), cfg.beta_logit_init))

    def enter(self, previous_input, previous_output, *, return_parts=False):
        if previous_input.shape != previous_output.shape:
            raise ValueError("stage input/output suffix must remain aligned")
        delta = previous_output - previous_input
        projected = self.reentry(delta)
        normalized = self.norm(projected)
        beta = self.beta_logits.sigmoid()
        update = beta * normalized
        result = previous_input + update + self.step_embeddings
        if return_parts:
            return result, dict(delta=delta, projected=projected, normalized=normalized, beta=beta, update=update)
        return result


class StageAdapters(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        # First W consumes exactly the old reference's W construction draws.
        self.stage1 = DeltaReentry(width, cfg)
        # Stage2 must be independent but must not shift primary LoRA draws.
        with torch.random.fork_rng(devices=[]):
            self.stage2 = DeltaReentry(width, cfg)


def expected_parameters(hidden=960, intermediate=2560, kv_width=320, cfg=AdapterConfig()):
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width), (hidden, hidden),
            (hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    unit = sum(i+o for i, o in dims)
    return dict(primary_lora=32*cfg.primary_rank*unit, stage1_lora=9*cfg.loop_rank*unit,
                stage2_lora=9*cfg.loop_rank*unit, two_reentry=2*(hidden*hidden+3*hidden))
