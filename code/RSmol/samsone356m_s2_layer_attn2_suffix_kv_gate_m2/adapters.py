"""All32 primary LoRA and independent selected-layer second-attention banks."""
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
    passes: int = 2
    loop_rank: int = 8
    loop_alpha: float = 16.
    loop_dropout: float = .05
    gate_logit_init: float = -2.
    gate_shape: str = "per_selected_layer_1_1_hidden"
    recurrence: str = "attention_residual_then_suffix_gated_attention_then_one_ffn"
    initialization_rng_policy: str = "match_delta_reentry_primary_cpu_draw_order_v1"
    reference_loop_rank: int = 8

    def __post_init__(self):
        if (any(type(x) is not int or x <= 0 for x in (self.primary_rank, self.reference_loop_rank, self.loop_rank))
                or self.primary_alpha <= 0 or self.primary_dropout != 0. or self.passes != 2
                or self.loop_alpha <= 0 or self.loop_dropout != .05 or self.gate_logit_init != -2.
                or self.gate_shape != "per_selected_layer_1_1_hidden"
                or self.recurrence != "attention_residual_then_suffix_gated_attention_then_one_ffn"
                or self.initialization_rng_policy != "match_delta_reentry_primary_cpu_draw_order_v1"):
            raise ValueError("invalid layer-local attention2 contract")

    def to_dict(self):
        return asdict(self)


def consume_reference_draw(shape):
    """Discard one temporary initializer tensor, never retain unused Parameters.

    The reference constructs a Linear(D,D) before installing LoRA and two
    loop-bank A matrices after each primary A within layers17..27. Matching
    those exact draws makes all primary A values and the post-init CPU RNG
    identical. Initialization runs on CPU before the model moves to CUDA;
    the meta inventory path allocates no real storage and consumes no RNG.
    """
    temporary = torch.empty(shape)
    nn.init.kaiming_uniform_(temporary, a=math.sqrt(5))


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

    def add_second_attention(self, cfg):
        if "attn_t2" in self.banks:
            raise ValueError("refusing to reset second-attention LoRA")
        self.banks["attn_t2"] = LoRABank(self.in_features, self.out_features,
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
def attention_bank(attention, bank):
    """Switch only q/k/v/o; FFN always uses its sole primary bank."""
    modules = [getattr(attention, name) for _, name in LORA_TARGETS[:4]]
    previous = [module.active_bank for module in modules]
    try:
        for module in modules:
            if bank not in module.banks:
                raise ValueError("missing attention LoRA bank")
            module.active_bank = bank
        yield
    finally:
        for module, old in zip(modules, previous):
            module.active_bank = old


def expected_parameters(hidden=960, intermediate=2560, kv_width=320, cfg=AdapterConfig()):
    from .contract import LOOP_LAYERS
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width), (hidden, hidden),
            (hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    return {"primary_lora": 32 * cfg.primary_rank * sum(i + o for i, o in dims),
            "second_attention_lora": len(LOOP_LAYERS) * cfg.loop_rank * sum(i + o for i, o in dims[:4]),
            "attention_gates": len(LOOP_LAYERS) * hidden}
