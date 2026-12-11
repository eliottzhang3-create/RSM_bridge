"""CPU FP64 calibration; raw logits stay authoritative and no radius is selected."""
import math
import numpy as np
from . import contract


def logsumexp(x):
    x = np.asarray(x, dtype=np.float64)
    maximum = float(x.max())
    return maximum + math.log(float(np.exp(x-maximum).sum()))


def candidate_ids(record):
    slots = [i for i, v in enumerate(record['candidate_token_ids']) if v is not None]
    ids = np.array([record['candidate_token_ids'][i] for i in slots], dtype=np.int64)
    gold = np.array([j for j, slot in enumerate(slots) if slot in record['gold_slots']], dtype=np.int64)
    if (len(slots) < 2 or not len(gold) or len(set(ids.tolist())) != len(ids)
            or len(set(record['gold_slots'])) != len(record['gold_slots'])
            or any(i not in slots for i in record['gold_slots'])):
        raise ValueError('invalid option/gold sets')
    return slots, ids, gold


def actual(logits, record):
    z = np.asarray(logits, dtype=np.float64)
    if z.shape != (contract.VOCAB,) or not np.isfinite(z).all():
        raise ValueError('complete finite34111 logits required')
    slots, ids, gold = candidate_ids(record)
    options = z[ids]
    mean = float(options.mean())
    x = options-mean
    radius = float(np.linalg.norm(x))
    shifted = z-z.max()
    denominator = logsumexp(shifted)
    labels = logsumexp(shifted[ids])
    gold_sum = logsumexp(shifted[ids[gold]])
    logp = options-options.max()
    logp = logp-logsumexp(logp)
    p = np.exp(logp)
    logmass = labels-denominator
    conditional = labels-gold_sum
    full = denominator-gold_sum
    return dict(centered_norm=radius, option_mean=mean, option_count=len(ids),
        below_norm_threshold=radius <= contract.EPSILON,
        predicted_slot=slots[int(options.argmax())],
        correct=slots[int(options.argmax())] in record['gold_slots'],
        nll_full=full, nll_conditional=conditional, log_label_mass=logmass,
        label_mass=float(math.exp(logmass)), gold_probability_full=float(math.exp(-full)),
        gold_probability_conditional=float(math.exp(-conditional)),
        entropy_normalized=float(-np.dot(p, logp)/math.log(len(ids))),
        label_mass_identity_error=full-(conditional-logmass),
        valid_slots=slots, option_logits=options.tolist())


def reconstruct(logits, record, radius):
    """Offline diagnostic only; does not implement or enable training/inference scaling."""
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('positive finite candidate radius required')
    z = np.asarray(logits, dtype=np.float64)
    _, ids, _ = candidate_ids(record)
    result = z.copy()
    mean = float(z[ids].mean())
    centered = z[ids]-mean
    r = float(np.linalg.norm(centered))
    if r > contract.EPSILON:
        result[ids] = mean+radius*centered/r
    # The identity branch preserves original option values exactly, with no epsilon.
    return result


def describe(values):
    x = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(x):
        return dict(n=0, mean=None, min=None, median=None, q75=None, max=None, quantiles={})
    if not np.isfinite(x).all():
        raise ValueError('nonfinite calibration statistic')
    points = (0, 1, 5, 25, 50, 75, 95, 99, 100)
    return dict(n=len(x), mean=float(x.mean()), min=float(x.min()), median=float(np.median(x)),
        q75=float(np.quantile(x, .75)), max=float(x.max()),
        quantiles={str(p): float(np.quantile(x, p/100)) for p in points})


def summarize(rows):
    keys = ('centered_norm', 'option_mean', 'correct', 'nll_full', 'nll_conditional',
            'label_mass', 'log_label_mass', 'entropy_normalized')
    out = {key: describe([float(r[key]) for r in rows]) for key in keys}
    out['below_norm_threshold'] = sum(r['below_norm_threshold'] for r in rows)
    out['label_mass_below_99pct'] = sum(r['label_mass'] < .99 for r in rows)/len(rows)
    out['label_mass_below_95pct'] = sum(r['label_mass'] < .95 for r in rows)/len(rows)
    return out


def candidate_radii(norms):
    stats = describe(norms)
    median = stats['median']
    if median is None or median <= contract.EPSILON:
        return stats, []
    values = [('M', median), ('1.1M', 1.1*median), ('1.2M', 1.2*median), ('Q75', stats['q75'])]
    return stats, [dict(name=name, radius=value, tau=1/value, ratio_to_M=value/median,
        within_user_bounds=.9*median <= value <= 1.5*median,
        within_recommended_band=median <= value <= 1.2*median,
        selected=False) for name, value in values]
