"""FP32 source-axis attention matching the official LoopRes CPU equation.

Only logits [sources,batch,sequence] are stacked, never full source tensors.
Raw values are mixed; RMS normalization applies to content keys only.
"""
import torch
from torch import nn


class LoopResRead(nn.Module):
    def forward(self, sources, query, content_query, norm):
        tensors = [pair[0] for pair in sources]
        if not tensors or any(t.shape != tensors[0].shape or t.dtype != torch.float32 for t in tensors):
            raise ValueError("LoopRes sources require matching FP32 shapes")
        bias = torch.stack([pair[1] for pair in sources]).float() @ query.float()
        key = norm.weight.float() * content_query.float()
        logits = torch.stack([(value.float() @ key) * torch.rsqrt(
            value.float().pow(2).mean(-1) + norm.variance_epsilon) for value in tensors])
        weights = (logits + bias.view(-1, *([1] * (logits.ndim-1)))).softmax(0)
        return sum(weight.unsqueeze(-1) * value.float() for weight, value in zip(weights, tensors))
