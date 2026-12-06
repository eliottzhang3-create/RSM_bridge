"""CPU-only candidate scoring and paired bootstrap with fixed sample identity."""
import math


def softmax(values):
    top=max(values);exps=[math.exp(v-top) for v in values];total=sum(exps)
    return [v/total for v in exps]


def decision(logits,record):
    # Accepts Torch or NumPy, but all persisted probabilities are computed in FP64.
    import numpy as np
    if hasattr(logits,'detach'):logits=logits.detach().cpu().numpy()
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim!=1 or not len(values) or not np.isfinite(values).all():raise ValueError('invalid full-vocabulary logits')
    ids=record['candidate_token_ids'];valid=[i for i,x in enumerate(ids) if x is not None]
    scores=[values[ids[i]] for i in valid];p=softmax(scores);by_slot=dict(zip(valid,p))
    pred=max(valid,key=lambda i:values[ids[i]])
    maximum=float(values.max());logz=maximum+math.log(float(np.exp(values-maximum).sum()))
    raw=[math.exp(values[ids[i]]-logz) if i in valid else None for i in range(len(ids))]
    result=dict(logits=[float(values[i]) if i is not None else None for i in ids],
                probabilities=[by_slot.get(i) for i in range(len(ids))],
                full_vocab_probabilities=raw,label_mass=sum(v for v in raw if v is not None),
                predicted_index=pred,gold_probability=by_slot[record['gold_index']],
                full_vocab_gold_probability=raw[record['gold_index']],correct=pred==record['gold_index'],
                margin=sorted(scores,reverse=True)[0]-sorted(scores,reverse=True)[1])
    return result


def validate(value,record):
    ids=record['candidate_token_ids'];valid=[i for i,x in enumerate(ids) if x is not None]
    for name in ('logits','probabilities','full_vocab_probabilities'):
        array=value[name]
        if len(array)!=len(ids) or any((v is None)!=(ids[i] is None) or v is not None and not math.isfinite(v) for i,v in enumerate(array)):
            raise ValueError('invalid decision values/null slots')
        if name!='logits' and any(v is not None and not 0<=v<=1 for v in array):
            raise ValueError('probability outside [0,1]')
    probs=softmax([value['logits'][i] for i in valid])
    if any(abs(p-value['probabilities'][i])>1e-12 for i,p in zip(valid,probs)):
        raise ValueError('candidate softmax differs')
    pred=max(valid,key=lambda i:value['logits'][i]);gold=record['gold_index']
    if (value['predicted_index']!=pred or value['correct']!=(pred==gold) or
            value['gold_probability']!=value['probabilities'][gold] or
            value['full_vocab_gold_probability']!=value['full_vocab_probabilities'][gold] or
            abs(value['label_mass']-sum(p for p in value['full_vocab_probabilities'] if p is not None))>1e-12 or
            not 0<=value['label_mass']<=1+1e-12):
        raise ValueError('decision summary differs')


def bootstrap(matrix,repeats=10000,seed=1234,clusters=None):
    import numpy as np
    values=np.asarray(matrix,dtype=np.float64)
    if values.ndim!=2 or not len(values) or not np.isfinite(values).all():raise ValueError('invalid bootstrap matrix')
    rng=np.random.default_rng(seed);size=len(values)
    if clusters is None:
        totals=values;counts=np.ones(size)
    else:
        labels=list(dict.fromkeys(clusters));index={v:i for i,v in enumerate(labels)}
        counts=np.zeros(len(labels));totals=np.zeros((len(labels),values.shape[1]))
        for row,label in zip(values,clusters):totals[index[label]]+=row;counts[index[label]]+=1
        size=len(labels)
    # Multinomial counts are exactly equivalent to sampling size units with replacement.
    samples=np.empty((repeats,values.shape[1]),dtype=np.float64)
    for start in range(0,repeats,128):
        n=min(128,repeats-start);weights=rng.multinomial(size,np.full(size,1/size),size=n)
        samples[start:start+n]=(weights@totals)/(weights@counts)[:,None]
    low,high=np.quantile(samples,[.025,.975],axis=0)
    return dict(low=low.tolist(),high=high.tolist(),repeats=repeats,seed=seed,
                interval='pointwise95_percentile',unit='audio_path_clusters' if clusters is not None else 'paired_questions')
