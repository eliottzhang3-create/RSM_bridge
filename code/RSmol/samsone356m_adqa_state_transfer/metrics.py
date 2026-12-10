"""Stable gold-set metrics, restricted to nonempty original option letter slots."""
import math


def from_vector(z,record):
    # numpy float64 accumulation on CPU; head is evaluated once on the true readout.
    import numpy as np
    z=np.asarray(z,dtype=np.float64)
    if z.ndim!=1 or not np.isfinite(z).all():raise ValueError('invalid full vocabulary logits')
    slots=[i for i,v in enumerate(record['candidate_token_ids']) if v is not None]
    ids=[record['candidate_token_ids'][i] for i in slots]
    if min(ids)<0 or max(ids)>=len(z):raise ValueError('label outside vocabulary')
    logits=z[ids];maximum=float(logits.max());logden=maximum+math.log(float(np.exp(logits-maximum).sum()))
    logp=logits-logden;p=np.exp(logp)
    gold=[j for j,i in enumerate(slots) if i in record['gold_slots']]
    wrong=[j for j in range(len(slots)) if j not in gold]
    if not gold or not wrong:raise ValueError('nonempty gold and competitor sets required')
    gm=float(logits[gold].max());loggold=gm+math.log(float(np.exp(logits[gold]-gm).sum()))
    vm=float(z.max());logv=vm+math.log(float(np.exp(z-vm).sum()))
    pred=slots[int(logits.argmax())]
    return dict(valid_slots=slots,label_logits=logits.tolist(),label_probabilities=p.tolist(),predicted_slot=pred,
        correct=pred in record['gold_slots'],gold_probability=float(p[gold].sum()),
        gold_margin=float(logits[gold].max()-logits[wrong].max()),gold_nll=float(logden-loggold),
        option_entropy=float(-(p*logp).sum()),option_entropy_normalized=float(-(p*logp).sum()/math.log(len(slots))),
        label_mass=float(math.exp(logden-logv)),full_vocab_gold_probability=float(math.exp(loggold-logv)))


def decision(logits,record):return from_vector(logits.detach().cpu().double().numpy(),record)


def validate(value,record):
    slots=[i for i,x in enumerate(record['candidate_token_ids']) if x is not None]
    if value.get('valid_slots')!=slots or len(value.get('label_logits',[]))!=len(slots):raise ValueError('candidate coverage differs')
    # Recompute restricted metrics from saved logits; finite/identity, no empirical tolerance gate.
    import numpy as np
    z=np.full(max(x for x in record['candidate_token_ids'] if x is not None)+1,-1000.,dtype=float)
    z[[record['candidate_token_ids'][i] for i in slots]]=value['label_logits']
    expected=from_vector(z,record)
    for k in expected:
        if k in ('label_mass','full_vocab_gold_probability'):continue
        if value[k]!=expected[k]:raise ValueError('saved decision differs: '+k)
    for k in ('label_mass','full_vocab_gold_probability'):
        if not isinstance(value[k],(int,float)) or not math.isfinite(value[k]) or not 0<=value[k]<=1+1e-12:
            raise ValueError('invalid vocabulary probability')
