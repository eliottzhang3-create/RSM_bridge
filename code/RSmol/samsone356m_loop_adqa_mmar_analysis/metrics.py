"""Only final-layer real-coda logits enter probability, margin and entropy metrics."""
import math
import numpy as np


def cosine(a,b):
    a,b=np.asarray(a,dtype=np.float64).ravel(),np.asarray(b,dtype=np.float64).ravel()
    denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/denominator) if denominator else None


def ratio(a,b):
    denominator=float(np.linalg.norm(b))
    return float(np.linalg.norm(a)/denominator) if denominator else None


def state_summary(value, regions):
    if value.ndim!=2 or len(regions)!=value.shape[0] or not np.isfinite(value).all():
        raise ValueError('state/regions shape or finite values differ')
    result={}
    for name in ('all','readout',*sorted(set(regions))):
        x=value if name=='all' else value[-1:] if name=='readout' else value[np.asarray(regions)==name]
        result[name]=dict(tokens=len(x),rms=float(np.sqrt(np.mean(x.astype(np.float64)**2))),l2=float(np.linalg.norm(x.astype(np.float64))))
    return result


def update_summary(previous,candidate,current,gate,origin,previous_update,regions):
    result={}
    for name in ('all','readout',*sorted(set(regions))):
        index=slice(None) if name=='all' else slice(-1,None) if name=='readout' else np.asarray(regions)==name
        old,c,new,g,h0=(np.asarray(v[index],dtype=np.float64) for v in (previous,candidate,current,gate,origin))
        d,u=c-old,new-old
        result[name]=dict(tokens=len(old),candidate_relative=ratio(d,old),effective_relative=ratio(u,old),
            retained_ratio=ratio(g*d,d),state_cosine=cosine(new,old),distance_from_h0=float(np.linalg.norm(new-h0)),
            update_cosine=cosine(u,previous_update[index]) if previous_update is not None else None,
            gate_mean=float(g.mean()),gate_std=float(g.std()),
            gate_quantiles={str(q):float(np.quantile(g,q)) for q in (.05,.25,.5,.75,.95)},
            fusion_identity_max_abs=float(np.max(np.abs(u-g*d))))
    return result


def readout(logits,row,candidate_ids):
    import torch
    z=logits.detach().cpu().double()
    if z.ndim!=1 or not bool(torch.isfinite(z).all()) or len(set(candidate_ids))!=len(candidate_ids):
        raise ValueError('invalid finite 1D output logits/slot IDs')
    indices=torch.tensor(candidate_ids,dtype=torch.long)
    local=z[indices];logp=torch.log_softmax(z,0);p=logp.exp()
    logq=torch.log_softmax(local,0);q=logq.exp()
    top=torch.topk(z,min(10,len(z)))
    slot=int(local.argmax());gold=row['gold_slots'];wrong=[j for j in range(len(indices)) if j not in gold]
    semantic=torch.stack([q[g].sum() for g in row['semantic_groups']])
    positive=semantic>0
    full_top=int(z.argmax());empty=[j for j,c in enumerate(row['choices']) if not c.strip()]
    result=dict(label_logits=local.tolist(),label_probabilities=q.tolist(),
        full_label_probabilities=p[indices].tolist(),label_mass=float(p[indices].sum()),
        empty_slot_probability=float(q[empty].sum()) if empty else 0.,
        nonempty_label_mass=float(p[indices[row['nonempty_slots']]].sum()),
        slot_entropy=float(-(q*logq).sum()),slot_entropy_normalized=float(-(q*logq).sum()/math.log(len(indices))),
        semantic_entropy_normalized=float(-(semantic[positive]*semantic[positive].log()).sum()/math.log(len(semantic)))
            if len(semantic)>1 else 0.,
        full_vocab_entropy=float(-(p*logp).sum()),label_top1=slot,
        label_top1_ties=[j for j,v in enumerate(local) if v==local.max()],
        correct_label=slot in gold if gold else None,
        gold_probability=float(q[gold].sum()) if gold else None,
        full_gold_probability=float(p[indices[gold]].sum()) if gold else None,
        margin=float(local[gold].max()-local[wrong].max()) if gold and wrong else None,
        random_label_accuracy=len(gold)/len(indices) if gold else None,
        full_vocab_top1=full_top,full_vocab_top1_is_original_label=full_top in candidate_ids,
        top_token_ids=top.indices.tolist(),top_logits=top.values.tolist(),
        semantic_group_probabilities=semantic.tolist(),readout='real_final_layer_after_coda_norm_head')
    return result,p.numpy()


def jsd(p,q):
    p,q=np.asarray(p,dtype=np.float64),np.asarray(q,dtype=np.float64)
    m=(p+q)/2
    def kl(a):
        enabled=a>0
        return float(np.sum(a[enabled]*np.log(a[enabled]/m[enabled])))
    return .5*(kl(p)+kl(q))
