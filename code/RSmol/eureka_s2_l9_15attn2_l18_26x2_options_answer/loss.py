"""Training-only option-subspace projection, independent unnormalized CE sums."""
import torch
from torch.nn import functional as F
from .contract import RADIUS, NORM_THRESHOLD, LETTER_WEIGHTS, TEXT_BETA, VOCAB


def project(logits, option_ids, gold_mask):
    if logits.ndim != 2 or logits.shape[1] != VOCAB or logits.dtype != torch.float32:
        raise ValueError('full Eureka151936 FP32 letter logits required')
    if (option_ids.ndim != 2 or option_ids.shape != gold_mask.shape
            or option_ids.shape[0] != logits.shape[0] or gold_mask.dtype != torch.bool):
        raise ValueError('invalid batched option/gold inventory')
    valid = option_ids >= 0
    if (not bool((valid.sum(-1) >= 2).all()) or bool((option_ids >= VOCAB).any())
            or bool((gold_mask & ~valid).any()) or not bool(gold_mask.any(-1).all())):
        raise ValueError('invalid effective option or gold set')
    if any(len(set(row[mask].tolist())) != int(mask.sum()) for row, mask in zip(option_ids, valid)):
        raise ValueError('duplicate option token')
    safe = option_ids.clamp_min(0)
    opt = logits.gather(1, safe)
    mean = (opt * valid).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
    x = (opt - mean) * valid
    # Avoid both divide-by-zero and sqrt(0)'s undefined backward. The inactive
    # branch has a literal constant denominator, never a detached real norm.
    square = x.square().sum(-1, keepdim=True)
    active = square > NORM_THRESHOLD ** 2
    norm = torch.sqrt(torch.where(active, square, torch.ones_like(square)))
    scaled = torch.where(active, RADIUS * x / norm, x)
    values = mean + scaled
    # Scatter only real slots: padding has no duplicate or overwrite target.
    batch, slot = valid.nonzero(as_tuple=True)
    linear = batch * VOCAB + option_ids[batch, slot]
    rebuilt = logits.flatten().scatter(0, linear, values[batch, slot]).view_as(logits)
    return rebuilt, dict(norm=torch.sqrt(square.detach()).squeeze(-1),
                         option_mean=mean.detach().squeeze(-1), below=(~active).squeeze(-1))


def full_gold_ce(logits, option_ids, gold_mask):
    safe = option_ids.clamp_min(0)
    selected = F.log_softmax(logits, dim=-1).gather(1, safe)
    return -torch.logsumexp(selected.masked_fill(~gold_mask, -torch.inf), dim=-1)


def letter_terms(logits, option_ids, gold_mask):
    ce, metrics = [], []
    for z in logits:
        normalized, geometry = project(z, option_ids, gold_mask)
        value = full_gold_ce(normalized, option_ids, gold_mask)
        ce.append(value)
        with torch.no_grad():
            valid = option_ids >= 0
            raw_opt = z.gather(1, option_ids.clamp_min(0)).masked_fill(~valid, -torch.inf)
            prediction = raw_opt.argmax(-1)
            correct = gold_mask.gather(1, prediction[:, None]).squeeze(1)
            mass = torch.exp(torch.logsumexp(raw_opt, -1) - torch.logsumexp(z, -1))
            metrics.append(torch.stack((geometry['norm'].sum(), geometry['option_mean'].sum(),
                mass.sum(), correct.float().sum(), geometry['below'].float().sum())))
    sums = torch.stack([x.sum() for x in ce])
    return sums, torch.stack(metrics)


def objective(terms, samples, tokens, world=1, real=True):
    if samples <= 0 or tokens <= 0:
        raise ValueError('both actual global-update denominators must be positive')
    weighted = (terms['letter_sums'] * terms['letter_sums'].new_tensor(LETTER_WEIGHTS)).sum()
    value = world * (weighted / samples + TEXT_BETA * terms['text_sum'] / tokens)
    return value if real else value * 0.0
