"""Added FP32 parameters only; all released Samsone modules stay frozen."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AdapterConfig:
    audio_width: int = 384
    memory_tokens: int = 150
    attention_width: int = 384
    attention_heads: int = 6
    ffn_width: int = 384
    mixer_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.
    audio_alpha_init: float = .9
    norm_eps: float = 1e-5
    rms_match_eps: float = 1e-6

    def __post_init__(self):
        dims = (self.audio_width, self.memory_tokens, self.attention_width,
                self.attention_heads, self.ffn_width, self.mixer_rank, self.lora_rank)
        if any(type(x) is not int or x <= 0 for x in dims):
            raise ValueError("positive integer adapter dimensions required")
        if self.attention_width % self.attention_heads or not 0 < self.audio_alpha_init < 1:
            raise ValueError("invalid attention heads/audio alpha")

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


def rms_match(src, ref, eps=1e-6):
    """LoopQwen per-token RMSMatch with the original additive eps convention."""
    return src * torch.sqrt((ref.square().mean(-1, keepdim=True) + eps) /
                            (src.square().mean(-1, keepdim=True) + eps))


def pool_blocks(blocks, tokens):
    """Four raw block outputs, identical non-overlapping temporal windows."""
    if len(blocks) != 4 or any(x.ndim != 3 or x.shape != blocks[0].shape for x in blocks):
        raise ValueError("four aligned Whisper block outputs required")
    batch, time, width = blocks[0].shape
    if time % tokens:
        raise ValueError("Whisper time axis must divide into identical pooling windows")
    return torch.stack([x.reshape(batch, tokens, time // tokens, width).mean(2) for x in blocks], 1)


class LoRALinear(nn.Module):
    def __init__(self, base, cfg):
        super().__init__()
        if not isinstance(base, nn.Linear) or any(p.requires_grad for p in base.parameters()):
            raise ValueError("LoRA must wrap a frozen native Linear")
        self.base = base
        self.in_features, self.out_features = base.in_features, base.out_features
        self.lora_a = nn.Linear(self.in_features, cfg.lora_rank, bias=False)
        self.lora_b = nn.Linear(cfg.lora_rank, self.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.scale = cfg.lora_alpha / cfg.lora_rank

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        return self.base(x) + self.lora_b(self.lora_a(x)) * self.scale


LORA_TARGETS = (("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
                ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"))


class WhisperMemory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(cfg.audio_width, cfg.audio_width, bias=False) for _ in range(4)])
        self.norms = nn.ModuleList([RMSNorm(cfg.audio_width, cfg.norm_eps) for _ in range(4)])

    def forward(self, pooled):
        # Pool -> independent Linear -> independent Norm; no aggregate norm.
        return torch.stack([norm(proj(pooled[:, i])) for i, (proj, norm) in
                            enumerate(zip(self.projections, self.norms))], 1)


class AudioCrossAttention(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.heads, self.head_dim = cfg.attention_heads, cfg.attention_width // cfg.attention_heads
        self.depth_selector = nn.Linear(hidden, 4, bias=True)
        self.q_proj = nn.Linear(hidden, cfg.attention_width, bias=False)
        self.k_proj = nn.Linear(cfg.audio_width, cfg.attention_width, bias=False)
        self.v_proj = nn.Linear(cfg.audio_width, cfg.attention_width, bias=False)
        self.o_proj = nn.Linear(cfg.attention_width, hidden, bias=False)

    def prepare(self, memory):
        b, s, t, _ = memory.shape
        shape = (b, s, t, self.heads, self.head_dim)
        return (self.k_proj(memory).reshape(shape).permute(0, 1, 3, 2, 4),
                self.v_proj(memory).reshape(shape).permute(0, 1, 3, 2, 4))

    def forward(self, text, kv):
        k, v = kv
        b, n, _ = text.shape
        weights = torch.sigmoid(self.depth_selector(text))  # [B,N,4]
        q = self.q_proj(text).reshape(b, n, self.heads, self.head_dim).transpose(1, 2)
        # Exact query-specific gated memory, distributed through bias-free K/V
        # maps to avoid [B,N,T,384] fused tensors. ONE softmax after summing logits.
        scores = sum((q @ k[:, s].transpose(-1, -2)) * weights[:, None, :, s, None] for s in range(4))
        probability = torch.softmax(scores * self.head_dim ** -.5, dim=-1)
        attended = sum((probability @ v[:, s]) * weights[:, None, :, s, None] for s in range(4))
        return self.o_proj(attended.transpose(1, 2).reshape(b, n, -1))


class TextEntry(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.norm_s, self.norm_h = RMSNorm(hidden, cfg.norm_eps), RMSNorm(hidden, cfg.norm_eps)
        self.gate_proj = nn.Linear(2 * hidden, cfg.ffn_width, bias=False)
        self.up_proj = nn.Linear(2 * hidden, cfg.ffn_width, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_width, hidden, bias=False)
        self.g_state = nn.Parameter(torch.zeros(2, hidden))
        self.g_ffn = nn.Parameter(torch.zeros(2, hidden))
        self.g_audio = nn.Parameter(torch.zeros(2, hidden))
        self.cross_attention = AudioCrossAttention(hidden, cfg)
        self.match_eps = cfg.rms_match_eps
        # Nonzero branches behind zero gates: gates learn on update1; branch
        # weights receive task gradients after gates open, without a dead branch.
        nn.init.normal_(self.down_proj.weight, std=1e-3)
        nn.init.normal_(self.cross_attention.o_proj.weight, std=1e-3)

    def forward(self, anchor, previous, kv, extra_pass):
        ns, nh = self.norm_s(previous), self.norm_h(anchor)
        joined = torch.cat((ns, nh), -1)
        delta = self.down_proj(F.silu(self.gate_proj(joined)) * self.up_proj(joined))
        audio = self.cross_attention(ns, kv)
        return (anchor + torch.tanh(self.g_state[extra_pass]) * (rms_match(ns, anchor, self.match_eps) - anchor)
                + torch.tanh(self.g_ffn[extra_pass]) * delta + torch.tanh(self.g_audio[extra_pass]) * audio)


class CrossPassMixer(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.norm = RMSNorm(hidden, cfg.norm_eps)
        self.down = nn.Linear(hidden, cfg.mixer_rank, bias=False)
        self.up = nn.Linear(cfg.mixer_rank, hidden, bias=False)
        self.gate = nn.Parameter(torch.zeros(2, hidden))
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, text, previous_final_text, extra_pass):
        return text + torch.tanh(self.gate[extra_pass]) * self.up(self.down(self.norm(previous_final_text)))


class FrozenAdapters(nn.Module):
    def __init__(self, hidden, cfg):
        super().__init__()
        self.whisper = WhisperMemory(cfg)
        self.entry = TextEntry(hidden, cfg)
        self.mixers = nn.ModuleList([CrossPassMixer(hidden, cfg) for _ in range(12)])
        self.audio_input = nn.Linear(hidden, hidden, bias=False)
        self.audio_loop = nn.Linear(hidden, hidden, bias=False)
        nn.init.eye_(self.audio_input.weight)
        nn.init.eye_(self.audio_loop.weight)
        self.audio_alpha_logit = nn.Parameter(torch.tensor(math.log(cfg.audio_alpha_init / (1 - cfg.audio_alpha_init))))

    def audio(self, original_projected, loop_state, *, first):
        alpha = torch.sigmoid(self.audio_alpha_logit)
        loop = loop_state if first else self.audio_loop(loop_state)
        return alpha * loop + (1 - alpha) * original_projected


def expected_parameters(hidden=960, intermediate=2560, kv_width=320, cfg=AdapterConfig()):
    a, c, f, r, l = cfg.audio_width, cfg.attention_width, cfg.ffn_width, cfg.mixer_rank, cfg.lora_rank
    return {
        "whisper": 4 * (a*a + a), "depth_selector": 4*hidden + 4,
        "cross_attention": 2*hidden*c + 2*a*c, "text_ffn": 5*hidden*f,
        "entry_norms_gates": 8*hidden, "mixers": 12 * (2*hidden*r + 3*hidden),
        "audio_feedback": 2*hidden*hidden + 1,
        "lora": 12*l * (9*hidden + 2*kv_width + 3*intermediate),
    }
