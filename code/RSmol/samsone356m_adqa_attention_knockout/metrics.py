"""Correct probability sums every matching original slot; CPU FP64 summaries."""
import math
from samsone356m_attention_knockout.metrics import softmax,bootstrap


def decision(logits,record):
    import numpy as np
    if hasattr(logits,'detach'):logits=logits.detach().cpu().numpy()
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():raise ValueError('invalid vocabulary logits')
    ids=record['candidate_token_ids'];valid=[i for i,t in enumerate(ids) if t is not None]
    gold=record['gold_slots'];wrong=[i for i in valid if i not in gold]
    if not gold or len(set(gold))!=len(gold) or not set(gold)<=set(valid):raise ValueError('invalid gold set')
    scores=[float(values[ids[i]]) for i in valid];p=dict(zip(valid,softmax(scores)))
    pred=max(valid,key=lambda i:values[ids[i]])
    top=float(values.max());logz=top+math.log(float(np.exp(values-top).sum()))
    raw=[math.exp(float(values[t])-logz) if t is not None else None for t in ids]
    return dict(logits=[float(values[t]) if t is not None else None for t in ids],
        probabilities=[p.get(i) for i in range(len(ids))],full_vocab_probabilities=raw,
        label_mass=sum(v for v in raw if v is not None),predicted_index=pred,gold_slots=gold,
        gold_probability=sum(p[i] for i in gold),full_vocab_gold_probability=sum(raw[i] for i in gold),
        correct=pred in gold,margin=float(max(values[ids[i]] for i in gold)-max(values[ids[i]] for i in wrong)) if wrong else None)


def validate(value,record):
    ids=record['candidate_token_ids'];valid=[i for i,t in enumerate(ids) if t is not None];gold=record['gold_slots']
    for name in ('logits','probabilities','full_vocab_probabilities'):
        array=value[name]
        if len(array)!=len(ids) or any((v is None)!=(ids[i] is None) or v is not None and not math.isfinite(v) for i,v in enumerate(array)):
            raise ValueError('decision shape/finite/null slots invalid')
        if name!='logits' and any(v is not None and not 0<=v<=1 for v in array):raise ValueError('invalid probability')
    probs=softmax([value['logits'][i] for i in valid])
    if any(abs(p-value['probabilities'][i])>1e-12 for i,p in zip(valid,probs)):raise ValueError('corrupt saved softmax')
    pred=max(valid,key=lambda i:value['logits'][i]);wrong=[i for i in valid if i not in gold]
    margin=max(value['logits'][i] for i in gold)-max(value['logits'][i] for i in wrong) if wrong else None
    if (value['gold_slots']!=gold or value['predicted_index']!=pred or value['correct']!=(pred in gold) or
        value['gold_probability']!=sum(value['probabilities'][i] for i in gold) or
        value['full_vocab_gold_probability']!=sum(value['full_vocab_probabilities'][i] for i in gold) or
        value['margin']!=margin or abs(value['label_mass']-sum(p for p in value['full_vocab_probabilities'] if p is not None))>1e-12):
        raise ValueError('saved decision summary differs')
