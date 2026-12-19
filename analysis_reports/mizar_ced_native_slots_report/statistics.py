"""Question-paired statistics from audited records; no model execution."""
import csv
import json
from pathlib import Path
import numpy as np
from extract import METRICS,REGIONS

HERE=Path(__file__).resolve().parent
NAMES={'mesh':['mesh_t1_direct','mesh_t1_bridge','mesh_t2'],'recursive':['recursive_t1','recursive_t2']}
PATHS=[('recursive',0,1,'普通循环 T1→T2'),('mesh',0,2,'MeSH direct→T2'),('mesh',1,2,'MeSH bridge→T2')]
CONDITIONS=['clean','silence'];COHORTS=['all','mmau','mmar']
B=5000;SEED=1234


def interval(v):
    v=np.asarray(v,float);v=v[np.isfinite(v)]
    if not len(v):return {'n':0,'mean':None,'lo':None,'hi':None}
    rng=np.random.default_rng(SEED);means=[]
    for s in range(0,B,100):
        means.extend(v[rng.integers(0,len(v),size=(min(100,B-s),len(v)))].mean(axis=1))
    lo,hi=np.quantile(means,[.025,.975])
    return {'n':len(v),'mean':float(v.mean()),'lo':float(lo),'hi':float(hi)}


def write_csv(name,rows):
    if not rows:return
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    data={t:dict(np.load(HERE/(t+'_compact.npz'))) for t in NAMES}
    meta=json.loads((HERE/'metadata.json').read_text(encoding='utf-8'))
    masks={c:np.ones(len(meta),dtype=bool) if c=='all' else np.asarray([r['benchmark']==c for r in meta]) for c in COHORTS}
    stats={'bootstrap':{'replicates':B,'seed':SEED,'unit':'paired_question','CI':'pointwise percentile95'},
           'behavior':[],'gains':[],'interactions':[],'transitions':[],'cross_model':[],'probability_changes':[]}
    for cohort,mask in masks.items():
        for t,names in NAMES.items():
            for c,condition in enumerate(CONDITIONS):
                for e,name in enumerate(names):
                    a=data[t]['behavior'][mask,c,e]
                    stats['behavior'].append({'cohort':cohort,'target':t,'condition':condition,'exit':name,
                        **{k:interval(a[:,j]) if k=='correct' else {'n':int(np.isfinite(a[:,j]).sum()),'mean':float(np.nanmean(a[:,j]))}
                           for j,k in enumerate(METRICS[:6])}})
        for t,a,b,label in PATHS:
            v=data[t]['behavior'][mask]
            clean=v[:,0,b,0]-v[:,0,a,0];silence=v[:,1,b,0]-v[:,1,a,0]
            stats['interactions'].append({'cohort':cohort,'path':label,'kind':'clean_gain_minus_silence_gain',**interval(clean-silence)})
            for c,condition in enumerate(CONDITIONS):
                delta=v[:,c,b]-v[:,c,a]
                stats['gains'].append({'cohort':cohort,'path':label,'condition':condition,**interval(delta[:,0])})
                x,y=v[:,c,a,0],v[:,c,b,0]
                stats['transitions'].append({'cohort':cohort,'path':label,'condition':condition,'n':len(x),
                    'corrected':int(((x==0)&(y==1)).sum()),'degraded':int(((x==1)&(y==0)).sum()),
                    'both_correct':int(((x==1)&(y==1)).sum()),'both_wrong':int(((x==0)&(y==0)).sum())})
                stats['probability_changes'].append({'cohort':cohort,'path':label,'condition':condition,
                    **{k:interval(delta[:,j]) for j,k in enumerate(METRICS) if k in ('nll_choice','nll_vocab','normalized_choice_entropy','letter_mass')},
                    'mass_penalty':interval(-delta[:,7][np.isfinite(delta[:,1])])})
        r=data['recursive']['behavior'][mask];m=data['mesh']['behavior'][mask]
        for e in (0,1):
            for c,condition in enumerate(CONDITIONS):
                values=m[:,c,2,0]-m[:,c,e,0]-r[:,c,1,0]+r[:,c,0,0]
                stats['cross_model'].append({'cohort':cohort,'kind':'mesh_gain_minus_recursive_gain',
                    'mesh_early':NAMES['mesh'][e],'condition':condition,**interval(values)})
            mi=(m[:,0,2,0]-m[:,0,e,0])-(m[:,1,2,0]-m[:,1,e,0])
            ri=(r[:,0,1,0]-r[:,0,0,0])-(r[:,1,1,0]-r[:,1,0,0])
            stats['cross_model'].append({'cohort':cohort,'kind':'audio_gain_interaction_mesh_minus_recursive',
                'mesh_early':NAMES['mesh'][e],'condition':'clean_minus_silence',**interval(mi-ri)})
        for c,condition in enumerate(CONDITIONS):
            stats['cross_model'].append({'cohort':cohort,'kind':'full_accuracy_mesh_minus_recursive',
                'condition':condition,**interval(m[:,c,2,0]-r[:,c,1,0])})
        for t,full in (('mesh',2),('recursive',1)):
            d=data[t]['behavior'][mask]
            stats['cross_model'].append({'cohort':cohort,'kind':'full_clean_minus_silence',
                'target':t,**interval(d[:,0,full,0]-d[:,1,full,0])})
    # RQ1: one prespecified family of 90 contrasts; paired questions are units.
    m=data['mesh'];labels=[];columns=[]
    for p in range(3):
        for d in range(2):
            for ra,rb in (('audio','options'),('audio','decision'),('options','decision')):
                for slot in range(5):
                    columns.append(m['route'][:,0,p,d,REGIONS.index(rb),slot]-m['route'][:,0,p,d,REGIONS.index(ra),slot])
                    labels.append({'phase':p,'direction':['write','read'][d],'before':ra,'after':rb,'slot':slot})
    x=np.stack(columns,axis=1);assert np.isfinite(x).all()
    mu=x.mean(axis=0);se=x.std(axis=0,ddof=1)/np.sqrt(len(x));center=x-mu
    rng=np.random.default_rng(SEED);maxima=[]
    denom=np.where(se>0,se,1.)
    for start in range(0,B,100):
        multipliers=rng.choice([-1.,1.],size=(min(100,B-start),len(x)))
        z=(multipliers@center)/len(x)/denom
        maxima.extend(abs(z).max(axis=1))
    critical=float(np.quantile(maxima,.95))
    stats['routing_contrasts']=[{**lab,'n':len(x),'mean':float(mean),'simultaneous_lo':float(mean-critical*s),
        'simultaneous_hi':float(mean+critical*s),'simultaneous_excludes_zero':bool(abs(mean)>critical*s)}
        for lab,mean,s in zip(labels,mu,se)]
    stats['routing_family']={'contrasts':90,'method':'paired_question_centered_Rademacher_multiplier_max_abs_t',
        'replicates':B,'seed':SEED,'simultaneous_coverage':.95,'critical_value':critical,
        'region_position_context_confounded':True}
    # Derived neutral geometry/readability, preserving individual question axes.
    stats['geometry']={}
    for name in ('route','route_entropy','route_argmax','memory_rms','slot_cos','update_rms',
        'source_coef','source_proj','source_component_rms','slot_proj','slot_component_rms','cancel','read_rms',
        'loop_route_jsd','clean_silence_route_jsd'):
        stats['geometry'][name]={cohort:np.nanmean(m[name][mask],axis=0).tolist() for cohort,mask in masks.items()}
    stats['lens']={cohort:np.nanmean(m['lenses'][mask],axis=0).tolist() for cohort,mask in masks.items()}
    stats['layers']={t:{cohort:{key:np.nanmean(a[key][mask],axis=0).tolist()
                    for key in ('layer_rms','loop_cos','loop_relative','source_rms')}
                    for cohort,mask in masks.items()} for t,a in data.items()}
    # Lens paired loop1→loop2, no coda; pointwise descriptive intervals.
    stats['lens_changes']=[]
    for c,condition in enumerate(CONDITIONS):
        for s in range(6):
            stats['lens_changes'].append({'condition':condition,'slot':s,
                **interval(m['lenses'][:,c,2,s,0]-m['lenses'][:,c,1,s,0])})
    stats['cohort_outcome_geometry']=[]
    for c,condition in enumerate(CONDITIONS):
        b=m['behavior'][:,c];x,y=b[:,1,0],b[:,2,0]
        for outcome,mask in [('错→对',(x==0)&(y==1)),('对→错',(x==1)&(y==0)),('都对',(x==1)&(y==1)),('都错',(x==0)&(y==0))]:
            stats['cohort_outcome_geometry'].append({'condition':condition,'outcome':outcome,'n':int(mask.sum()),
                'C2_projection':interval(m['source_proj'][mask,c,2,8,3]),
                'C2_effective_coefficient':interval(m['source_coef'][mask,c,2,8,3]),
                'final_read_entropy':interval(m['route_entropy'][mask,c,2,1,8]),
                'slot2_final_read_probability':interval(m['route'][mask,c,2,1,8,2])})
    # Exact deterministic zero-waveform audio invariance across questions.
    stats['silence_audio_range']={key:float(np.nanmax(np.ptp(m[key][:,1,...,0,:],axis=0))) for key in ('source_coef','route')}
    for name in ('gains','interactions','transitions','cross_model','routing_contrasts','lens_changes'):
        write_csv(name+'.csv',stats[name])
    write_csv('probability_changes.csv',[{k:v for k,v in r.items() if not isinstance(v,dict)}|
        {metric+'_'+key:v for metric,item in r.items() if isinstance(item,dict) for key,v in item.items()}
        for r in stats['probability_changes']])
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    (HERE/'statistics.json').write_text(json.dumps(clean(stats),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    for key in ('interactions','cross_model'):
        print(key,json.dumps([r for r in stats[key] if r['cohort']=='all'],ensure_ascii=False),flush=True)
    print('final clean Decision source coefficients',np.mean(m['source_coef'][:,0,2,8],axis=0))
    print('final clean Decision source projections',np.mean(m['source_proj'][:,0,2,8],axis=0))
    print('clean routes',np.mean(m['route'][:,0,:,:, [0,3,8]],axis=0))
    print('clean lens accuracy',np.mean(m['lenses'][:,0,:,:,0],axis=0))


if __name__=='__main__':main()
