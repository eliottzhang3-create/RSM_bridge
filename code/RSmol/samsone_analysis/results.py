"""Question-weighted aggregation with full original denominators."""
import csv
import math
from collections import Counter
from . import config,storage


def csv_write(path,rows):
    rows=list(rows)
    if not rows:return
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def merge(parts,expected):
    rows=[r for part in parts for r in part]
    indices=[r['index'] for r in rows]
    if len(indices)!=len(set(indices)) or set(indices)!=set(expected):raise ValueError('rank merge missing/duplicate/unexpected questions')
    return sorted(rows,key=lambda r:r['index'])


def eligible(r,clean,silent):
    if r['gold_index'] is None:return False,'unmapped_gold'
    if not clean['correct']:return False,'clean_incorrect'
    if silent['correct']:return False,'silence_correct'
    if clean['gold_probability']<=silent['gold_probability']:return False,'nonpositive_gap'
    return True,'qualifying'


def select(manifest,screening):
    rows=merge([screening],range(len(manifest['records'])))
    lookup={r['index']:r for r in rows}
    qualifying=[i for i in manifest['shuffle_order'] if lookup[i]['eligible']]
    reason=manifest['task']=='reasonaqa'
    status='INSUFFICIENT_QUALIFYING' if reason and len(qualifying)<500 else 'NO_QUALIFYING' if not qualifying else 'SELECTED'
    chosen=sorted(qualifying[:500] if reason else qualifying) if status=='SELECTED' else []
    return storage.seal(dict(status=status,task=manifest['task'],manifest_sha256=manifest['manifest_sha256'],
                             screening_sha256=storage.object_sha(rows),screened=len(rows),qualifying=len(qualifying),
                             exclusion_counts=dict(Counter(r['reason'] for r in rows)),
                             qualifying_in_shuffle_order=qualifying,selected_indices=chosen,
                             selected_groups=dict(Counter(manifest['records'][i]['group'] for i in chosen))))


def score(rows,records):
    n=len(rows)
    correct=sum(r['decision']['correct'] for r in rows)
    return dict(n=n,correct=correct,accuracy=correct/n if n else None,
                unmapped_gold=sum(records[r['index']]['gold_index'] is None for r in rows))


def ablation(directory,manifest,by_condition):
    records=manifest['records'];baseline={r['index']:r for r in by_condition['baseline']};summary=[]
    groups=['all',*sorted({r['group'] for r in records})]
    for name,rows in by_condition.items():
        for group in groups:
            subset=[r for r in rows if group=='all' or records[r['index']]['group']==group]
            base=[baseline[r['index']] for r in subset]
            item=dict(condition=name,group=group,**score(subset,records),baseline_accuracy=score(base,records)['accuracy'],
                      correct_to_wrong=sum(baseline[r['index']]['decision']['correct'] and not r['decision']['correct'] for r in subset),
                      wrong_to_correct=sum(not baseline[r['index']]['decision']['correct'] and r['decision']['correct'] for r in subset),
                      prediction_flips=sum(baseline[r['index']]['decision']['predicted_index']!=r['decision']['predicted_index'] for r in subset))
            item['accuracy_delta']=item['accuracy']-item['baseline_accuracy'] if subset else None
            summary.append(item)
        storage.write_jsonl(directory/f'{name}.jsonl',rows)
    csv_write(directory/'accuracy.csv',summary)
    return dict(status='PASS',conditions=len(by_condition),rows_per_condition=len(records),
                total_forward_decisions=sum(map(len,by_condition.values())),summaries=summary)


def cka(directory,manifest,rows,repeats,run_sha256=None):
    import numpy as np
    import torch
    from . import metrics
    from .runtime import VIEWS
    values=[]
    for row in rows:
        expected=dict(index=row['index'],row_sha256=row['record_sha256'])
        if run_sha256 is not None:expected['run_sha256']=run_sha256
        value,_=storage.tensor_read(directory/'features'/f'{row["index"]:05d}.pt',expected)
        if value.shape!=(30,3,576) or value.dtype!=torch.float32:raise ValueError('invalid CKA pooled feature file')
        values.append(value.numpy())
    merged=np.stack(values,axis=1) # [30,100,3,576]; merge examples before CKA.
    matrices={};table=[]
    for view_index,view in enumerate(VIEWS):
        features=merged[:,:,view_index,:]
        for debiased in (False,True):
            name=f'{view}_{"debiased" if debiased else "standard"}'
            actual=metrics.matrix(features,debiased)
            mean,std=metrics.permutation_null(features,debiased,repeats,config.SEED)
            matrices[name]=actual;matrices[name+'_null_mean']=mean;matrices[name+'_null_std']=std
            for i in range(30):
                for j in range(30):table.append(dict(view=view,estimator='debiased' if debiased else 'standard',layer_i=i+1,layer_j=j+1,
                                                     cka=float(actual[i,j]),null_mean=float(mean[i,j]),null_std=float(std[i,j])))
    np.savez_compressed(directory/'pooled_features.npz',**{v:merged[:,:,i,:] for i,v in enumerate(VIEWS)})
    np.savez_compressed(directory/'cka_matrices.npz',**matrices)
    csv_write(directory/'cka.csv',table)
    storage.write_json(directory/'row_map.json',[dict(index=r['index'],key=r['key'],dataset=r['dataset']) for r in manifest['records']])
    return dict(status='PASS',examples=len(rows),layers=30,views=list(VIEWS),feature_shape=[30,len(rows),576],
                matrices=6,metric_dtype='float64',permutation_repeats=repeats,capture='raw_post_block_before_final_norm')


def rr(patched,clean,silent):
    gap=clean-silent
    if not gap>0:raise ValueError('RR requires a strictly positive unmodified denominator')
    value=(patched-silent)/gap
    if not math.isfinite(value):raise ValueError('nonfinite restoration ratio')
    return value


def rr_stats(rows,repeats=2000):
    import numpy as np
    a=np.array([r['rr'] for r in rows],dtype=np.float64)
    if not len(a):return dict(n=0,mean=None,median=None,ci_low=None,ci_high=None,q05=None,q25=None,q75=None,q95=None,negative=0,above_one=0)
    rng=np.random.default_rng(config.SEED)
    # Each bootstrap unit is one question, not a token or an individual patch.
    means=np.empty(repeats)
    for start in range(0,repeats,100):
        count=min(100,repeats-start);means[start:start+count]=a[rng.integers(len(a),size=(count,len(a)))].mean(1)
    q=np.quantile(a,[.05,.25,.5,.75,.95]);ci=np.quantile(means,[.025,.975])
    return dict(n=len(a),mean=float(a.mean()),median=float(q[2]),ci_low=float(ci[0]),ci_high=float(ci[1]),
                q05=float(q[0]),q25=float(q[1]),q75=float(q[3]),q95=float(q[4]),
                negative=int((a<0).sum()),above_one=int((a>1).sum()))


def tracing(directory,manifest,selection,screening,by_layer):
    import numpy as np
    records=manifest['records'];lookup={r['index']:r for r in screening}
    groups=['all',*sorted({r['group'] for r in records})];summary=[];probability=[];sensitivity=[]
    chosen=selection['selected_indices'];matrix=np.empty((len(chosen),30),dtype=np.float64)
    for layer,rows in by_layer.items():
        patched=[]
        for row in rows:
            screen=lookup[row['index']];clean=screen['clean']['gold_probability'];silent=screen['silent']['gold_probability']
            patched.append(dict(index=row['index'],group=records[row['index']]['group'],layer=layer,
                                p_clean=clean,p_silence=silent,p_patched=row['decision']['gold_probability'],gap=clean-silent,
                                rr=rr(row['decision']['gold_probability'],clean,silent)))
        for group in groups:
            sub=[r for r in patched if group=='all' or r['group']==group]
            summary.append(dict(layer=layer,group=group,**rr_stats(sub)))
            for threshold in (0.,1e-8,1e-6,1e-4,1e-3,.01):
                sensitivity.append(dict(layer=layer,group=group,min_gap_exclusive=threshold,**rr_stats([r for r in sub if r['gap']>threshold])))
            probability.append(dict(layer=layer,group=group,n=len(sub),
                                    p_clean=float(np.mean([r['p_clean'] for r in sub])) if sub else None,
                                    p_silence=float(np.mean([r['p_silence'] for r in sub])) if sub else None,
                                    p_patched=float(np.mean([r['p_patched'] for r in sub])) if sub else None))
        for j,row in enumerate(patched):matrix[j,layer-1]=row['rr']
        storage.write_jsonl(directory/f'patch_{layer:02d}.jsonl',rows)
        storage.write_jsonl(directory/f'rr_{layer:02d}.jsonl',patched)
    np.save(directory/'rr_matrix.npy',matrix)
    storage.write_json(directory/'row_map.json',[dict(index=i,key=records[i]['key'],group=records[i]['group']) for i in chosen])
    csv_write(directory/'restoration.csv',summary);csv_write(directory/'probabilities.csv',probability)
    csv_write(directory/'gap_sensitivity.csv',sensitivity)
    return dict(status='PASS',selected=len(chosen),layers=30,total_patches=len(chosen)*30,bootstrap_repeats=2000,
                rr='mean_of_question_ratios_no_epsilon_no_clip',summaries=summary)
