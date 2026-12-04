"""Distances of each question's last token, then equal-question aggregation."""
import numpy as np
from . import config


def distances(states):
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != config.BOUNDARIES or not np.isfinite(x).all():
        raise ValueError('expected finite [29, hidden] last-position states')
    norms = np.linalg.norm(x, axis=-1)
    if np.any(norms <= 0): raise ValueError('angular distance undefined for zero-norm state')
    u = x/norms[:, None]
    cosine = np.clip(u@u.T, -1., 1.)  # roundoff guard, NOT clipping angle statistics
    angle = np.arccos(cosine)/np.pi
    np.fill_diagonal(angle, 0.)
    relative = np.linalg.norm(np.diff(x, axis=0), axis=-1)/norms[:-1]
    if not np.isfinite(angle).all() or not np.isfinite(relative).all(): raise ValueError('nonfinite angular/update metric')
    return dict(angles=angle, adjacent=np.diag(angle, 1).copy(), norms=norms, relative_update=relative)


def validate_decision(record, decision):
    import math
    scores, probs = decision['logprobs'], decision['probabilities']
    valid = record['choice_valid_mask']; gold = record['gold_index']
    if len(scores) != len(valid) or len(probs) != len(valid): raise ValueError('candidate count differs')
    for s, p, enabled in zip(scores, probs, valid):
        if not enabled:
            if s is not None or p is not None: raise ValueError('invalid choice is not null')
        elif not (isinstance(s, (float, int)) and math.isfinite(s) and s <= 0 and
                  isinstance(p, (float, int)) and math.isfinite(p) and
                  abs(p-math.exp(s)) <= 8*max(math.ulp(p), math.ulp(math.exp(s)))):
            raise ValueError('candidate full-vocabulary logprob/probability differs')
    pred = max((i for i, enabled in enumerate(valid) if enabled), key=lambda i: scores[i])
    if (decision['predicted_index'] != pred or decision['correct'] != (gold is not None and pred == gold)
            or decision['gold_probability'] != (None if gold is None else probs[gold])):
        raise ValueError('saved candidate prediction/GT probability differs')


def boot_means(values, repeats, seed, batch=40):
    """Resample whole questions with multinomial counts, preserving all layers."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or len(x) < 1 or repeats < 1 or not np.isfinite(x).all():
        raise ValueError('nonempty finite [questions, measurements] and positive repeats required')
    rng = np.random.default_rng(seed); n = len(x); p = np.full(n, 1/n)
    output = np.empty((repeats, x.shape[1]), dtype=np.float64)
    for start in range(0, repeats, batch):
        count = min(batch, repeats-start)
        weights = rng.multinomial(n, p, size=count)/n
        output[start:start+count] = weights@x
    return output
