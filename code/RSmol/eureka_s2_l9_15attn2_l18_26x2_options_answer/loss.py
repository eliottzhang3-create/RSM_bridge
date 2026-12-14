"""Two raw-logit full-vocabulary letter CEs and independent final text CE sum."""
import torch
from torch.nn import functional as F
from .contract import LETTER_WEIGHTS,TEXT_BETA,VOCAB


def letter_terms(logits,targets,option_ids,gold_mask):
    if len(logits) != len(LETTER_WEIGHTS):
        raise ValueError('exactly two letter exits required')
    if (targets.ndim != 1 or targets.dtype != torch.long
            or option_ids.ndim != 2 or option_ids.shape != gold_mask.shape
            or option_ids.shape[0] != len(targets) or gold_mask.dtype != torch.bool):
        raise ValueError('invalid native first-letter target/option inventory')
    valid = option_ids >= 0
    if (not bool((valid.sum(-1) >= 2).all()) or bool((option_ids >= VOCAB).any())
            or bool((gold_mask & ~valid).any()) or not bool(gold_mask.any(-1).all())
            or not bool(((option_ids == targets[:,None]) & gold_mask).any(-1).all())):
        raise ValueError('first letter must be the original valid gold option token')
    if any(len(set(row[mask].tolist())) != int(mask.sum()) for row,mask in zip(option_ids,valid)):
        raise ValueError('duplicate option token')
    ce,metrics = [],[]
    for z in logits:
        if z.shape != (len(targets),VOCAB) or z.dtype != torch.float32:
            raise ValueError('full Eureka151936 FP32 raw logits required')
        # Ordinary single-target CE over the ENTIRE vocabulary. Option IDs and
        # equivalent-gold slots are validation/diagnostics only, never a loss
        # projection, subset softmax or summed gold probability.
        ce.append(F.cross_entropy(z,targets,reduction='sum'))
        with torch.no_grad():
            opt = z.gather(1,option_ids.clamp_min(0))
            mean = (opt*valid).sum(-1)/valid.sum(-1)
            norm = ((opt-mean[:,None])*valid).norm(dim=-1)
            raw_opt = opt.masked_fill(~valid,-torch.inf)
            prediction = raw_opt.argmax(-1)
            correct = gold_mask.gather(1,prediction[:,None]).squeeze(1)
            mass = torch.exp(torch.logsumexp(raw_opt,-1)-torch.logsumexp(z,-1))
            metrics.append(torch.stack((norm.sum(),mean.sum(),mass.sum(),correct.float().sum())))
    return torch.stack(ce),torch.stack(metrics)


def objective(terms,samples,tokens,world=1,real=True):
    if samples <= 0 or tokens <= 0 or terms['letter_sums'].shape != (len(LETTER_WEIGHTS),):
        raise ValueError('two exit sums and positive actual global-update denominators required')
    weighted = (terms['letter_sums']*terms['letter_sums'].new_tensor(LETTER_WEIGHTS)).sum()
    value = world*(weighted/samples+TEXT_BETA*terms['text_sum']/tokens)
    return value if real else value*0.0
