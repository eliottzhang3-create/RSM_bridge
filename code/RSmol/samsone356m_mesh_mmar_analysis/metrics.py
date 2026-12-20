"""Stable full-vocabulary and original-candidate decision metrics."""
import math


def decision(logits, row, candidate_ids):
    import torch
    z = logits.detach().cpu().double()
    if z.ndim != 1 or not bool(torch.isfinite(z).all()) or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError('finite one-dimensional logits and distinct candidates required')
    selected = z[candidate_ids]
    logp = z-torch.logsumexp(z, 0)
    logq = selected-torch.logsumexp(selected, 0)
    q = logq.exp(); p = logp.exp()
    top = int(selected.argmax()); gold = row['gold_slot']
    valid = gold is not None
    wrong = [j for j in range(len(candidate_ids)) if j != gold]
    nll_q = float(-logq[gold]) if valid else None
    nll_p = float(-logp[candidate_ids[gold]]) if valid else None
    target = torch.zeros_like(q)
    if valid:
        target[gold] = 1
    nonempty = [j for j,c in enumerate(row['choices']) if c.strip()]
    masked_top = max(nonempty, key=lambda j:float(selected[j]))
    order = torch.topk(z, min(10, len(z)))
    entropy = float(-(q*logq).sum())
    logmass = float(torch.logsumexp(logp[candidate_ids], 0))
    result = dict(candidate_logits=selected.tolist(), candidate_probabilities=q.tolist(),
        vocab_candidate_log_probabilities=logp[candidate_ids].tolist(),
        vocab_candidate_probabilities=p[candidate_ids].tolist(),
        vocab_logsumexp=float(torch.logsumexp(z, 0)), candidate_logsumexp=float(torch.logsumexp(selected, 0)),
        letter_mass=math.exp(logmass), log_letter_mass=logmass,
        entropy=entropy, entropy_normalized=entropy/math.log(len(candidate_ids)),
        vocab_entropy=float(-(p*logp).sum()), nll_choice=nll_q, nll_vocab=nll_p,
        nll_identity_residual=nll_p-nll_q+logmass if valid else None,
        brier=float(((q-target)**2).sum()) if valid else None,
        predicted_slot=top, correct=bool(valid and top == gold), gold_available=valid,
        correct_rank=1+sum(float(v)>float(selected[gold]) for v in selected) if valid else None,
        gold_margin=float(selected[gold]-selected[wrong].max()) if valid else None,
        top1_top2_margin=float(selected.topk(2).values.diff().abs()[0]), confidence=float(q[top]),
        ties=[j for j,v in enumerate(selected) if v == selected.max()],
        empty_slot_probability=float(q[[j for j in range(len(q)) if j not in nonempty]].sum()),
        nonempty_predicted_slot=masked_top, nonempty_correct=bool(valid and masked_top == gold),
        vocab_top1=int(z.argmax()), top_token_ids=order.indices.tolist(), top_logits=order.values.tolist())
    return result
