"""FP64 stable probabilities, leakage identity, signed geometry and exact four-corner algebra."""
import math
import numpy as np

CONDITIONAL=('correct','gold_probability','max_probability','entropy_normalized','nll_conditional','margin_top1','margin_set')


def lse(x):
    x=np.asarray(x,dtype=np.float64)
    maximum=float(x.max())
    return maximum+math.log(float(np.exp(x-maximum).sum()))


def slots(record):
    valid=[i for i,x in enumerate(record['candidate_token_ids']) if x is not None]
    gold=[j for j,i in enumerate(valid) if i in record['gold_slots']]
    if len(valid)<2 or not gold or len(set(record['gold_slots']))!=len(record['gold_slots']):raise ValueError('invalid candidate/gold sets')
    if any(i not in valid for i in record['gold_slots']):raise ValueError('gold slot is invalid')
    return valid,gold


def conditional(z,record):
    valid,gold=slots(record);z=np.asarray(z,dtype=np.float64)
    if z.shape!=(len(valid),) or not np.isfinite(z).all():raise ValueError('invalid valid-option logits')
    y=z-z.max();den=lse(y);logp=y-den;p=np.exp(logp);wrong=[j for j in range(len(valid)) if j not in gold]
    ng=den-lse(y[gold]);pred=valid[int(z.argmax())]
    return dict(valid_slots=valid,label_logits=z.tolist(),label_probabilities=p.tolist(),predicted_slot=pred,
        correct=pred in record['gold_slots'],gold_probability=float(p[gold].sum()),max_probability=float(p.max()),
        entropy_normalized=float(-(p*logp).sum()/math.log(len(valid))),nll_conditional=float(ng),
        margin_top1=float(z[gold].max()-z[wrong].max()) if wrong else None,
        margin_set=float(lse(y[gold])-lse(y[wrong])) if wrong else None,
        top1_ties=[valid[i] for i,x in enumerate(z) if x==z.max()],ranked_slots=[valid[i] for i in np.argsort(-z,kind='stable')])


def actual(z,record):
    z=np.asarray(z,dtype=np.float64);valid,gold=slots(record)
    ids=[record['candidate_token_ids'][i] for i in valid]
    if z.ndim!=1 or not np.isfinite(z).all() or min(ids)<0 or max(ids)>=len(z):raise ValueError('invalid vocabulary logits')
    out=conditional(z[ids],record);y=z-z.max();den=lse(y);labels=lse(y[ids]);gold_lse=lse(y[np.asarray(ids)[gold]])
    logmass=labels-den;nll=den-gold_lse
    centered=z-z.mean();x=z[ids]-z[ids].mean();fullp=np.exp(y-den)
    out.update(nll_full_vocab=float(nll),log_label_mass=float(logmass),label_mass=float(math.exp(logmass)),
        gold_probability_full_vocab=float(math.exp(gold_lse-den)),leakage_nll=float(-logmass),
        nll_identity_error=float(nll-(out['nll_conditional']-logmass)),
        vocab_entropy=float(-(fullp*(y-den)).sum()),vocab_top1=int(z.argmax()),
        vocab_raw_norm=float(np.linalg.norm(z)),vocab_centered_norm=float(np.linalg.norm(centered)),
        option_raw_norm=float(np.linalg.norm(z[ids])),option_centered_norm=float(np.linalg.norm(x)),
        option_centered_rms=float(np.linalg.norm(x)/math.sqrt(len(ids))))
    return out


def geometry(x,y):
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    rs,rt=float(np.linalg.norm(x)),float(np.linalg.norm(y))
    out=dict(radius_s=rs,radius_t=rt,radius_ratio=rt/rs if rs else None,
        radius_change=rt-rs,scale_group='expanded' if rt>rs else 'contracted' if rt<rs else 'unchanged',
        cosine=None,angle_degrees=None,alpha=None,relative_residual=None,sin_identity_error=None,
        projection_group='undefined_zero_norm',defined=bool(rs and rt))
    if not out['defined']:return out
    dot=float(np.dot(x,y));alpha=dot/(rs*rs);cos=float(np.clip(dot/(rs*rt),-1.,1.))
    residual=float(np.linalg.norm(y-alpha*x)/rt);sintheta=math.sqrt(max(0.,1.-cos*cos))
    out.update(cosine=cos,angle_degrees=math.degrees(math.acos(cos)),alpha=alpha,relative_residual=residual,
        sin_identity_error=residual-sintheta,
        projection_group='projection_amplified_alpha_gt1' if alpha>1 else 'positive_projection_alpha_le1' if alpha>0 else 'nonpositive_projection_alpha_le0')
    return out


def transition(before,after,record,s,t):
    valid,gold=slots(record);ids=[record['candidate_token_ids'][i] for i in valid]
    za=np.asarray(before,dtype=np.float64);zb=np.asarray(after,dtype=np.float64)
    a,b=actual(za,record),actual(zb,record)
    x=za[ids]-za[ids].mean();y=zb[ids]-zb[ids].mean();g=geometry(x,y)
    changed=a['predicted_slot']!=b['predicted_slot']
    out=dict(pair=f'T{s}_to_T{t}',source=s,target=t,k=len(valid),source_correct=a['correct'],target_correct=b['correct'],
        outcome='correct_to_correct' if a['correct'] and b['correct'] else 'correct_to_wrong' if a['correct'] else 'wrong_to_correct' if b['correct'] else 'wrong_to_wrong',
        top1_changed=changed,ranking_changed=a['ranked_slots']!=b['ranked_slots'],geometry=g,
        vocabulary_geometry=dict(raw=geometry(za,zb),centered=geometry(za-za.mean(),zb-zb.mean())),
        leakage=dict(nll_full_delta=b['nll_full_vocab']-a['nll_full_vocab'],nll_conditional_delta=b['nll_conditional']-a['nll_conditional'],
            leakage_delta=b['leakage_nll']-a['leakage_nll'],label_mass_delta=b['label_mass']-a['label_mass']))
    out['decision_group']=('changed_' if changed else 'unchanged_')+('source_correct' if a['correct'] else 'source_wrong')
    out['source_winner_probability_delta']=b['label_probabilities'][valid.index(a['predicted_slot'])]-a['max_probability']
    out['max_probability_delta']=b['max_probability']-a['max_probability']
    out['leakage']['delta_identity_error']=out['leakage']['nll_full_delta']-out['leakage']['nll_conditional_delta']-out['leakage']['leakage_delta']
    corners={'ss':conditional(x,record),'tt':conditional(y,record),'ts':None,'st':None};effects={}
    if g['defined']:
        corners['ts']=conditional(g['radius_ratio']*x,record)
        corners['st']=conditional(y/g['radius_ratio'],record)
        if corners['ts']['predicted_slot']!=corners['ss']['predicted_slot'] or corners['st']['predicted_slot']!=corners['tt']['predicted_slot']:
            raise ValueError('positive radius scaling unexpectedly changed argmax')
        for key in CONDITIONAL:
            if any(corners[c][key] is None for c in corners):
                effects[key]=None;continue
            ss,ts,st,tt=(float(corners[c][key]) for c in ('ss','ts','st','tt'))
            radial=.5*((ts-ss)+(tt-st));angular=.5*((st-ss)+(tt-ts));interaction=tt-ts-st+ss
            effects[key]=dict(actual_delta=tt-ss,radius_only=ts-ss,direction_only=st-ss,
                radius_shapley=radial,direction_shapley=angular,interaction=interaction,
                shapley_sum_error=radial+angular-(tt-ss),corner_sum_error=(ts-ss)+(st-ss)+interaction-(tt-ss))
    out.update(corners=corners,effects=effects)
    return out


def question(z,record):
    from . import config
    z=np.asarray(z)
    if z.shape!=(3,config.VOCAB) or z.dtype!=np.float32 or not np.isfinite(z).all():raise ValueError('three complete float32 vocabulary vectors required')
    return dict(exits={name:actual(z[t],record) for t,name in enumerate(config.EXITS)},
        transitions={f'T{s}_to_T{t}':transition(z[s-1],z[t-1],record,s,t) for s,t in config.PAIRS})
