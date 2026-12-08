"""Only primary LoRA is installed; reference RNG draws preserve A initialization."""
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
    passes: int = 1
    initialization_rng_policy: str = "match_delta_reentry_primary_cpu_draw_order_v1"
    reference_loop_rank: int = 8

    def __post_init__(self):
        if (any(type(x) is not int or x <= 0 for x in (self.primary_rank, self.reference_loop_rank))
                or self.primary_alpha <= 0 or self.primary_dropout != 0. or self.passes != 1
                or self.initialization_rng_policy != "match_delta_reentry_primary_cpu_draw_order_v1"):
            raise ValueError("invalid single-pass primary LoRA contract")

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


class PrimaryLoRALinear(nn.Module):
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

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.banks["primary"](x)


LORA_TARGETS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
                ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


def expected_parameters(hidden=960, intermediate=2560, kv_width=320, cfg=AdapterConfig()):
    dims = [(hidden, hidden), (hidden, kv_width), (hidden, kv_width), (hidden, hidden),
            (hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    return {"primary_lora": 32 * cfg.primary_rank * sum(i + o for i, o in dims)}
