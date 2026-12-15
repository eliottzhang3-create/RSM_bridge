"""Single-letter diagnostics, keeping full-vocabulary and choice probabilities."""
import math


def logsumexp(values):
    largest = max(values)
    return largest + math.log(math.fsum(math.exp(x-largest) for x in values))


def selected(record, option_logits, vocabulary_logsumexp, vocabulary_entropy,
             vocabulary_argmax_id=None):
    valid, gold = record['choice_valid_mask'], record['gold_index']
    if len(option_logits) != len(valid) or sum(valid) < 2:
        raise ValueError('candidate slot coverage differs')
    for value, enabled in zip(option_logits, valid):
        if (enabled and (type(value) not in (float, int) or not math.isfinite(value))
                or not enabled and value is not None):
            raise ValueError('nonfinite candidate logit or non-null blank slot')
    if (not math.isfinite(vocabulary_logsumexp) or not math.isfinite(vocabulary_entropy)
            or gold is not None and (type(gold) is not int or not 0 <= gold < len(valid) or not valid[gold])):
        raise ValueError('invalid full-vocabulary summary or gold slot')
    indices = [i for i, enabled in enumerate(valid) if enabled]
    choice_lse = logsumexp([option_logits[i] for i in indices])
    if choice_lse > vocabulary_logsumexp + 2e-5:
        raise ValueError('candidate mass exceeds full vocabulary')
    logq = [value-choice_lse if enabled else None for value, enabled in zip(option_logits, valid)]
    logp = [value-vocabulary_logsumexp if enabled else None for value, enabled in zip(option_logits, valid)]
    q = [math.exp(value) if enabled else None for value, enabled in zip(logq, valid)]
    p = [math.exp(value) if enabled else None for value, enabled in zip(logp, valid)]
    ranked = sorted(indices, key=lambda i: -option_logits[i])
    prediction = ranked[0]
    entropy = -math.fsum(q[i]*logq[i] for i in indices)
    return {
        'option_logits': option_logits, 'vocabulary_logsumexp': vocabulary_logsumexp,
        'vocabulary_entropy': vocabulary_entropy, 'vocabulary_argmax_id': vocabulary_argmax_id,
        'option_logprobs_vocab': logp, 'option_probabilities_vocab': p,
        'option_logprobs_choice': logq, 'option_probabilities_choice': q,
        'log_letter_mass': choice_lse-vocabulary_logsumexp, 'letter_mass': math.fsum(p[i] for i in indices),
        'choice_entropy': entropy, 'normalized_choice_entropy': entropy/math.log(len(indices)),
        'prediction_index': prediction, 'prediction_letter': chr(97+prediction),
        'prediction_text': record['choices'][prediction],
        'correct': gold is not None and prediction == gold,
        'gold_index': gold, 'gold_probability_choice': None if gold is None else q[gold],
        'gold_probability_vocab': None if gold is None else p[gold],
        'nll_choice': None if gold is None else -logq[gold],
        'nll_vocab': None if gold is None else -logp[gold],
        'gold_margin': None if gold is None else option_logits[gold] - max(option_logits[i] for i in indices if i != gold),
        'top1_top2_margin': option_logits[ranked[0]] - option_logits[ranked[1]],
        'tie': option_logits[ranked[0]] == option_logits[ranked[1]],
    }


def from_logits(record, logits):
    import torch
    if logits.ndim != 1 or logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()):
        raise ValueError('expected finite FP32 vocabulary vector')
    logp = logits.log_softmax(-1)
    lse = float(logits.logsumexp(-1))
    entropy = float(-(logp.exp()*logp).sum())
    ids = torch.tensor(record['candidate_token_ids'], device=logits.device, dtype=torch.long)
    if bool((ids < 0).any()) or bool((ids >= logits.numel()).any()) or ids.unique().numel() != ids.numel():
        raise ValueError('candidate IDs invalid or repeated')
    values = logits.index_select(0, ids).tolist()
    values = [float(x) if enabled else None for x, enabled in zip(values, record['choice_valid_mask'])]
    return selected(record, values, lse, entropy, int(logits.argmax()))


def paired(before, after):
    p, q = before['option_probabilities_choice'], after['option_probabilities_choice']
    if len(p) != len(q) or [x is None for x in p] != [x is None for x in q]:
        raise ValueError('paired slots differ')
    jsd = 0.
    for left, right in zip(p, q):
        if left is None:
            continue
        mean = (left+right)/2
        if left:
            jsd += .5*left*math.log(left/mean)
        if right:
            jsd += .5*right*math.log(right/mean)
    names = {(False, True): 'corrected', (True, False): 'degraded',
             (True, True): 'both_correct', (False, False): 'both_wrong'}
    result = {'transition': names[before['correct'], after['correct']],
              'prediction_changed': before['prediction_index'] != after['prediction_index'], 'jsd': jsd}
    for key in ('correct', 'nll_choice', 'nll_vocab', 'choice_entropy', 'normalized_choice_entropy',
                'letter_mass', 'gold_probability_choice', 'gold_probability_vocab', 'gold_margin'):
        result['delta_'+key] = (None if before[key] is None or after[key] is None
                                else float(after[key])-float(before[key]))
    return result
