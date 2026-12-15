"""Sample-weighted raw option metrics; all operations are outside autograd."""
import torch

THRESHOLD = 1e-4
PAIRS = ((0, 1), (1, 2), (0, 2))


def size(exits):
    if exits not in (1, 2, 3):
        raise ValueError('one, two or three exits required')
    return 1 + exits * 5 + sum(j < exits for i, j in PAIRS) * 7


@torch.no_grad()
def statistics(logits, ids, gold):
    exits = len(logits)
    size(exits)
    valid = ids.ge(0)
    if ids.shape != gold.shape or gold.dtype != torch.bool or bool((gold & ~valid).any()):
        raise ValueError('invalid option/gold masks')
    if not bool((valid.sum(-1) >= 2).all()) or not bool(gold.any(-1).all()):
        raise ValueError('at least two options and a valid gold required')
    if any(len(set(row[mask].tolist())) != int(mask.sum()) for row, mask in zip(ids, valid)):
        raise ValueError('duplicate option token IDs')
    out = [torch.tensor(ids.shape[0], dtype=torch.float64, device=ids.device)]
    norms, predictions, correct, confidences = [], [], [], []
    for z in logits:
        if z.dtype != torch.float32 or z.ndim != 2 or z.shape[0] != ids.shape[0]:
            raise ValueError('raw FP32 first-letter logits required')
        if bool((ids >= z.shape[-1]).any()):
            raise ValueError('option token outside vocabulary')
        a = z.detach().gather(1, ids.clamp_min(0)).masked_fill(~valid, 0.)
        if not bool(torch.isfinite(a).all()):
            raise ValueError('nonfinite option logits')
        mean = a.sum(-1, keepdim=True) / valid.sum(-1, keepdim=True)
        r = ((a - mean) * valid).norm(dim=-1)
        masked = a.masked_fill(~valid, -torch.inf)
        p = masked.softmax(-1)
        pred = masked.argmax(-1)
        ok = gold.gather(1, pred[:, None]).squeeze(1)
        confidence = p.gather(1, pred[:, None]).squeeze(1)
        out.extend(v.double().sum() for v in (a.norm(dim=-1), r, ok, confidence, r <= THRESHOLD))
        norms.append(r); predictions.append(pred); correct.append(ok); confidences.append(confidence)
    if exits > 1:
        for i, j in PAIRS:
            if j >= exits:
                continue
            good = norms[i] > THRESHOLD
            same = predictions[i] == predictions[j]
            wrong_same = same & ~correct[i] & ~correct[j]
            out.extend(v.double().sum() for v in (
                norms[j][good] / norms[i][good], good,
                ~correct[i] & correct[j], correct[i] & ~correct[j], same, wrong_same,
                (confidences[j] - confidences[i])[wrong_same]))
    return torch.stack(out)


def summarize(total, exits):
    if total.numel() != size(exits) or not bool(torch.isfinite(total).all()):
        raise ValueError('invalid globally reduced diagnostic totals')
    values = total.detach().cpu().tolist()
    n = int(values[0])
    if n <= 0 or values[0] != n:
        raise ValueError('positive actual sample count required')
    names = ('option_logit_l2_mean', 'option_centered_norm_mean', 'option_accuracy',
             'option_max_probability_mean', 'small_centered_norm_fraction')
    result = dict(actual_samples=n, raw_metrics_by_exit={}, raw_norm_ratio_mean={},
                  raw_norm_ratio_valid_samples={}, transitions={})
    for i in range(exits):
        result['raw_metrics_by_exit'][f'T{i+1}'] = dict(zip(names,
            (v/n for v in values[1+i*5:1+(i+1)*5])))
    if exits > 1:
        offset = 1 + exits * 5
        for p, (i, j) in enumerate((i, j) for i, j in PAIRS if j < exits):
            ratio, count, w2r, r2w, same, wrong_same, delta = values[offset+p*7:offset+(p+1)*7]
            if j == i + 1:
                key = f'T{j+1}/T{i+1}'
                result['raw_norm_ratio_mean'][key] = ratio/count if count else None
                result['raw_norm_ratio_valid_samples'][key] = int(count)
            result['transitions'][f'T{i+1}->T{j+1}'] = dict(
                wrong_to_right_fraction=w2r/n, right_to_wrong_fraction=r2w/n,
                net_correction_fraction=(w2r-r2w)/n, unchanged_prediction_fraction=same/n,
                unchanged_wrong_samples=int(wrong_same),
                unchanged_wrong_confidence_delta_mean=delta/wrong_same if wrong_same else None)
    return result
