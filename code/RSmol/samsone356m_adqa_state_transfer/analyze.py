"""One Full-correct cohort, paired pass2/3 versus pass1, CPU-only numerical exports and figures."""
import csv
import json
from samsone_stage1 import common
from . import config,arguments,results

METRICS=('correct','gold_probability','gold_margin','gold_nll','option_entropy_normalized','label_mass')


def bootstrap(x,repeats,seed=config.SEED):
    import numpy as np
    if len(x)==0:raise ValueError('no Full-correct questions selected')
    rng=np.random.default_rng(seed);flat=x.reshape(len(x),-1);rep=np.empty((repeats,flat.shape[1]),dtype=np.float64)
    # Identical sampled question weights for every condition/metric; bounded working memory.
    for start in range(0,repeats,128):
        count=min(128,repeats-start);idx=rng.integers(0,len(x),size=(count,len(x)))
        w=np.zeros((count,len(x)),dtype=np.float64)
        for i in range(count):w[i]=np.bincount(idx[i],minlength=len(x))
        rep[start:start+count]=(w@flat)/len(x)
    lo,hi=np.quantile(rep,[.025,.975],axis=0).reshape(2,*x.shape[1:])
    return x.mean(0),lo,hi


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def analyze(a):
    import numpy as np
    binding,manifest,samples,uuids,controls,reports=results.collect(a.output_dir)
    selected=[(r,s) for r,s in zip(manifest['records'],samples) if s['baseline']['selected']]
    if not selected:raise ValueError('Full-correct selection is empty')
    conditions=config.conditions();lookup={c['id']:i for i,c in enumerate(conditions)}
    base=np.array([[s['baseline']['full'][m] for m in METRICS] for r,s in selected],dtype=float)
    values=np.array([[[p['decision'][m] for m in METRICS] for p in s['patches']] for r,s in selected],dtype=float)
    vsfull=values-base[:,None,:]
    pair_indices=[(i,lookup[f"pass1_L{c['physical_layer']:02d}_{c['region']}"]) for i,c in enumerate(conditions) if c['donor_pass']!=1]
    paired=np.stack([values[:,i]-values[:,j] for i,j in pair_indices],axis=1)
    all_values=np.concatenate((values,vsfull,paired),axis=1)
    mean,lo,hi=bootstrap(all_values,a.bootstrap_repeats)
    table=[];pairs=[]
    for i,c in enumerate(conditions):
        row=dict(condition=c['id'],donor_pass=c['donor_pass'],physical_layer=c['physical_layer'],
            donor_logical_layer=c['donor_logical_layer'],region=c['region'],n=len(selected),
            destroyed=int((1-values[:,i,0]).sum()),retained=int(values[:,i,0].sum()))
        for j,m in enumerate(METRICS):
            for name,v in (('',mean[i,j]),('_lo',lo[i,j]),('_hi',hi[i,j]),
                           ('_minus_Full',mean[108+i,j]),('_minus_Full_lo',lo[108+i,j]),('_minus_Full_hi',hi[108+i,j])):
                row[m+name]=float(v)
        for key in ('recipient_norm','donor_norm','delta_norm','relative_delta','cosine'):
            v=[s['patches'][i]['patch_audit'][key] for r,s in selected if s['patches'][i]['patch_audit'][key] is not None]
            row[key+'_mean']=float(np.mean(v)) if v else None
        # A diagnostic on the combined cohort, without introducing separate analysis groups.
        wrong=[s for r,s in selected if not s['baseline']['loop']['correct']]
        row['adopted_clean_Loop_wrong_label']=sum(s['patches'][i]['decision']['predicted_slot']==s['baseline']['loop']['predicted_slot'] for s in wrong)
        row['clean_Loop_wrong_denominator']=len(wrong)
        table.append(row)
    for p,(i,j) in enumerate(pair_indices):
        c=conditions[i];row=dict(comparison=f"pass{c['donor_pass']}_minus_pass1",physical_layer=c['physical_layer'],region=c['region'],
            n=len(selected),improved=int(((values[:,i,0]==1)&(values[:,j,0]==0)).sum()),
            worsened=int(((values[:,i,0]==0)&(values[:,j,0]==1)).sum()))
        for m,name in enumerate(METRICS):
            row[name+'_delta']=float(mean[216+p,m]);row[name+'_lo']=float(lo[216+p,m]);row[name+'_hi']=float(hi[216+p,m])
        pairs.append(row)
    folder=a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed{config.SEED}';folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/'condition_metrics.csv',table);write_csv(folder/'paired_vs_pass1.csv',pairs)
    with (folder/'selection.jsonl').open('w',encoding='utf-8',newline='\n') as out:
        for r,s in selected:out.write(json.dumps(dict(id=r['id'],row_index=r['row_index'],full=s['baseline']['full'],loop=s['baseline']['loop']))+'\n')
    with (folder/'baseline_all3000.jsonl').open('w',encoding='utf-8',newline='\n') as out:
        for r,s in zip(manifest['records'],samples):out.write(json.dumps(dict(id=r['id'],row_index=r['row_index'],selected=s['baseline']['selected'],
            full=s['baseline']['full'],loop=s['baseline']['loop']))+'\n')
    np.savez_compressed(folder/'paired_question_metrics.npz',values=values,full_baseline=base,paired_vs_pass1=paired,
        ids=np.asarray([r['id'] for r,s in selected]),row_indices=np.asarray([r['row_index'] for r,s in selected]),
        conditions=np.asarray([c['id'] for c in conditions]),metrics=np.asarray(METRICS))
    scientific='REVIEW_REQUIRED' if any(c['scientific_status']!='READY' for c in controls) else 'READY'
    summary=dict(status='PASS',scientific_status=scientific,protocol=binding['protocol'],rows=len(samples),selected=len(selected),
        expected_selected_diagnostic=990,selected_matches_previous_990=len(selected)==990,conditions=108,patches=108*len(selected),
        full_correct_all3000=sum(s['baseline']['full']['correct'] for s in samples),loop_correct_all3000=sum(s['baseline']['loop']['correct'] for s in samples),
        selected_baseline_accuracy=1.,cohort='all_Full_correct_combined',
        score_scope='next_option_letter_after_native_answer_cue_not_official_free_generation',
        bootstrap=dict(repeats=a.bootstrap_repeats,seed=config.SEED,unit='paired_question',interval='pointwise_95percent',simultaneous=False),
        units='CSV probabilities/accuracy 0..1; plots percentages or percentage points',gpu_uuids=uuids,
        baseline_gold_probability_mean=float(base[:,1].mean()),
        limitations=['Full-selected conditional accuracy is not overall ADQA accuracy.',
            'Cross-model full replacement also measures representation compatibility; compare pass2/3 to pass1.',
            'At layer25 donor anchors are pre-gate C_t, not fused H_t.',
            'Pointwise intervals are exploratory across108 conditions; no simultaneous or multiplicity claim.',
            'No norm matching, interpolation, generated answer, or complete-option likelihood.'])
    try:
        from .plot import plot
        summary['plots']=plot(folder,table,pairs,len(selected),float(base[:,1].mean()))
    except ImportError as exc:
        summary.update(status='PASS_NUMERIC_PLOTS_UNAVAILABLE',plots=[],plot_error=repr(exc))
    common.write_json(folder/'summary.json',summary)
    return summary


def main(argv=None):
    a=arguments.parse(argv)
    with __import__('samsone_eval.storage',fromlist=['output_lock']).output_lock(a.output_dir):summary=analyze(a)
    print(json.dumps(summary),flush=True)
    return 0 if summary['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
