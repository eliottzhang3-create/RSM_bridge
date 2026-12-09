"""CPU-only paired tables, bootstrap intervals and exported final-exit figures."""
import argparse
import csv
import io
import json
from pathlib import Path
import numpy as np
from samsone_stage1 import common
from . import config, storage

GROUPS=('both_correct','loop_only','full_only','both_wrong')
FIELDS=('correct_label','gold_probability','margin','slot_entropy_normalized','label_mass','full_vocab_entropy')


def group(loop,full):
    if loop is None or full is None:return 'ineligible'
    return ('both_correct' if full else 'loop_only') if loop else ('full_only' if full else 'both_wrong')


def bootstrap(values,replicates=10000,seed=1234,clusters=None):
    """One resampled question/cluster index set for all columns and differences."""
    x=np.asarray(values,dtype=np.float64)
    if x.ndim!=2:raise ValueError('2D question-by-metric table required')
    if len(x)==0:return [dict(n=0,mean=None,ci95=None) for _ in range(x.shape[1])]
    valid=np.isfinite(x);filled=np.where(valid,x,0.);counts=valid.astype(np.int64)
    sums=filled
    if clusters is not None:
        if len(clusters)!=len(x):raise ValueError('cluster IDs do not match paired rows')
        unique={v:i for i,v in enumerate(dict.fromkeys(clusters))}
        sums=np.zeros((len(unique),x.shape[1]));totals=np.zeros_like(sums,dtype=np.int64)
        for i,key in enumerate(clusters):sums[unique[key]]+=filled[i];totals[unique[key]]+=counts[i]
        counts=totals
    n=valid.sum(0);means=np.divide(filled.sum(0),n,out=np.full(x.shape[1],np.nan),where=n>0)
    rng=np.random.default_rng(seed);samples=np.full((replicates,x.shape[1]),np.nan)
    chunk=max(1,min(64,1000000//max(1,len(sums)*x.shape[1])))
    for start in range(0,replicates,chunk):
        ids=rng.integers(0,len(sums),size=(min(chunk,replicates-start),len(sums)))
        numerator=sums[ids].sum(1);denominator=counts[ids].sum(1)
        samples[start:start+len(ids)]=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
    result=[]
    for j in range(x.shape[1]):
        enabled=np.isfinite(samples[:,j])
        result.append(dict(n=int(n[j]),mean=float(means[j]) if n[j] else None,
            ci95=np.quantile(samples[enabled,j],[.025,.975]).tolist() if enabled.any() else None))
    return result


def paired(catalog,loop,full):
    result=[]
    for sample,l,f in zip(catalog,loop,full):
        lc,fc=l['native_score']['correct'],f['native_score']['correct']
        le=l['protocols']['letter']['exits'];fe=f['protocols']['letter']['exits']['Full']
        item=dict(id=sample['id'],row_index=sample['row_index'],category=sample['category'],modality=sample['modality'],
            source=sample['source'],audio_relative=sample['audio_relative'],question=sample['question'],
            choices=sample['choices'],gold_slots=sample['gold_slots'],gold_unavailable_reason=sample['gold_unavailable_reason'],
            slot_count=len(sample['choices']),nonempty_count=len(sample['nonempty_slots']),
            duplicate_choices=len(sample['semantic_groups'])!=len(sample['choices']),
            loop_text=l['generation']['generated_text'],full_text=f['generation']['generated_text'],
            loop_generated_tokens=len(l['generation']['generated_token_ids']),full_generated_tokens=len(f['generation']['generated_token_ids']),
            loop_parse_status=(l['native_score'].get('parsed') or {}).get('status'),
            full_parse_status=(f['native_score'].get('parsed') or {}).get('status'),
            native_loop_correct=lc,native_full_correct=fc,native_group=group(lc,fc),
            letter_group=group(le['T3']['correct_label'],fe['correct_label']))
        values={'native.loop_minus_full_accuracy':float(lc)-float(fc)}
        for model,r in (('loop',l),('full',f)):
            for p in config.PROTOCOLS:
                for exit_name,v in r['protocols'][p]['exits'].items():
                    fields=FIELDS if p=='letter' else ('full_vocab_entropy','label_mass')
                    for name in fields:
                        values[f'{p}.{model}.{exit_name}.{name}']=v[name]
        for left,right in (('T1','T2'),('T2','T3'),('T1','T3')):
            for name in FIELDS:
                a,b=le[left][name],le[right][name]
                values[f'letter.{left}_to_{right}.{name}']=b-a if a is not None and b is not None else None
        for name in FIELDS:
            a,b=fe[name],le['T3'][name]
            values[f'letter.T3_minus_Full.{name}']=b-a if a is not None and b is not None else None
        item['metrics']=values;result.append(item)
    return result


def summaries(items,replicates):
    names=list(items[0]['metrics'])
    matrix=np.array([[r['metrics'][k] if r['metrics'][k] is not None else np.nan for k in names] for r in items],dtype=np.float64)
    intervals=dict(zip(names,bootstrap(matrix,replicates)))
    def grouped(column):
        result={}
        for key in GROUPS:
            selected=[r for r in items if r[column]==key]
            subset=np.array([[r['metrics'][k] if r['metrics'][k] is not None else np.nan for k in names] for r in selected],dtype=np.float64).reshape(len(selected),len(names))
            result[key]=dict(n=len(selected),metrics=dict(zip(names,bootstrap(subset,replicates))),
                interpretation='descriptive grouping selected by final '+column+' outcomes; pointwise intervals')
        return result
    descriptive,letter_descriptive=grouped('native_group'),grouped('letter_group')
    selected=['native.loop_minus_full_accuracy','letter.T1_to_T3.correct_label','letter.T3_minus_Full.correct_label']
    cluster_matrix=matrix[:,[names.index(k) for k in selected]]
    cluster=dict(zip(selected,bootstrap(cluster_matrix,replicates,clusters=[r['audio_relative'] for r in items])))
    return intervals,descriptive,dict(unit='canonical_audio_path_within_dataset',metrics=cluster,
        limitation='different paths with identical audio bytes are not identified; no audio hashing'),letter_descriptive


def state_summaries(rows,items):
    result={}
    for p in config.PROTOCOLS:
        result[p]={}
        def summarize(selected):
            region_values,anchor_values={},{}
            for r in selected:
                for name,regions in r['protocols'][p]['anchors'].items():
                    for region,features in regions.items():
                        for feature in ('rms','l2'):
                            anchor_values.setdefault(name+'.'+region+'.'+feature,[]).append(features[feature])
                for t,regions in r['protocols'][p]['updates'].items():
                    for region,features in regions.items():
                        for name,value in features.items():
                            if name in ('tokens','gate_quantiles') or value is None:continue
                            region_values.setdefault(t+'.'+region+'.'+name,[]).append(value)
                        for q,value in features['gate_quantiles'].items():
                            region_values.setdefault(t+'.'+region+'.gate_q'+q,[]).append(value)
            def stats(values):
                return {key:dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)),
                    q05=float(np.quantile(v,.05)),q95=float(np.quantile(v,.95))) for key,v in values.items()}
            return dict(n=len(selected),macro_by_question=stats(region_values),anchor_macro_by_question=stats(anchor_values))
        result[p]['all']=summarize(rows)
        for column in ('native_group','letter_group'):
            result[p]['by_'+column]={key:summarize([r for r,item in zip(rows,items) if item[column]==key]) for key in GROUPS}
    return result


def subgroup_statistics(items):
    result={}
    for field in ('category','modality','source','slot_count','duplicate_choices'):
        values=sorted({str(r[field]) for r in items if isinstance(r[field],(str,int,bool)) and str(r[field]).strip()})
        if not values:continue
        if len(values)>100:
            result[field]=dict(status='NOT_EXPANDED',distinct_values=len(values));continue
        result[field]={}
        for value in values:
            selected=[r for r in items if isinstance(r[field],(str,int,bool)) and str(r[field])==value]
            n=len(selected);lc=sum(r['native_loop_correct'] for r in selected);fc=sum(r['native_full_correct'] for r in selected)
            result[field][value]=dict(n=n,native_loop_correct=lc,native_full_correct=fc,native_accuracy_difference=(lc-fc)/n,
                native_groups={g:sum(r['native_group']==g for r in selected) for g in GROUPS},
                letter_groups={g:sum(r['letter_group']==g for r in selected) for g in (*GROUPS,'ineligible')})
    return result


def write_csv(path,rows):
    buffer=io.StringIO(newline='');flat=[]
    for row in rows:
        item={k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v) for k,v in row.items() if k!='metrics'}
        item.update(row['metrics']);flat.append(item)
    writer=csv.DictWriter(buffer,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    path.write_text(buffer.getvalue(),encoding='utf-8-sig',newline='')


def plots(directory,dataset,items,overall,states,transitions,cross):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def save(fig,name):
        fig.tight_layout();fig.savefig(directory/(name+'.png'),dpi=180);fig.savefig(directory/(name+'.svg'));plt.close(fig)
    counts=[sum(r['native_group']==g for r in items) for g in GROUPS]
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(GROUPS,counts);ax.set_ylabel('Questions')
    ax.set_title(f'{dataset.upper()} native paired outcomes; N={len(items)}');save(fig,'native_four_groups')
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,field in zip(axes.flat,FIELDS):
        values=[overall[f'letter.loop.T{t}.{field}'] for t in range(4)]
        y=[v['mean'] if v['mean'] is not None else np.nan for v in values]
        lo=[v['ci95'][0] if v['ci95'] else np.nan for v in values];hi=[v['ci95'][1] if v['ci95'] else np.nan for v in values]
        ax.plot(range(4),y,marker='o',label='Loop real coda');ax.fill_between(range(4),lo,hi,alpha=.18)
        baseline=overall[f'letter.full.Full.{field}']['mean']
        if baseline is not None:ax.axhline(baseline,linestyle='--',color='black',label='Full')
        ax.set_xticks(range(4),['T0','T1','T2','T3']);ax.set_title(field);ax.legend(fontsize=8)
    fig.suptitle(f'{dataset.upper()} LETTER forced-slot readouts; pointwise 95% CI; no full-answer exit decoding')
    save(fig,'letter_real_coda_exits')
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    for ax,(name,count) in zip(axes,transitions.items()):
        matrix=np.array([[count['wrong_wrong'],count['wrong_right']],[count['right_wrong'],count['right_right']]])
        ax.imshow(matrix,cmap='Blues');ax.set_xticks([0,1],['wrong','right']);ax.set_yticks([0,1],['wrong','right'])
        ax.set_xlabel('Later exit');ax.set_ylabel('Earlier exit');ax.set_title(name+f'; n={int(matrix.sum())}')
        for (y,x),value in np.ndenumerate(matrix):ax.text(x,y,str(value),ha='center',va='center')
    save(fig,'letter_transition_counts')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for p,rowaxes in zip(config.PROTOCOLS,axes):
        stats=states[p]['all']['macro_by_question']
        regions=sorted({k.split('.')[1] for k in stats if k.endswith('.gate_mean')})
        for ax,field in zip(rowaxes,('gate_mean','candidate_relative','effective_relative')):
            matrix=np.array([[stats.get(f'{t}.{r}.{field}',{}).get('mean',np.nan) for r in regions] for t in (1,2,3)])
            im=ax.imshow(matrix,aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax)
            ax.set_xticks(range(len(regions)),regions,rotation=90,fontsize=6);ax.set_yticks(range(3),['t1','t2','t3'])
            ax.set_title(p+' '+field)
    save(fig,'boundary_gate_and_updates')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(range(4),[overall[f'native.loop.T{t}.full_vocab_entropy']['mean'] for t in range(4)],marker='o')
    axes[0].axhline(overall['native.full.Full.full_vocab_entropy']['mean'],linestyle='--',color='black',label='Full')
    axes[0].set_xticks(range(4),['T0','T1','T2','T3']);axes[0].set_title('NATIVE next-token vocabulary entropy');axes[0].legend()
    matrix=np.array([[cross[g][h] for h in (*GROUPS,'ineligible')] for g in GROUPS])
    axes[1].imshow(matrix,cmap='Blues',aspect='auto');axes[1].set_yticks(range(4),GROUPS,fontsize=7)
    axes[1].set_xticks(range(5),(*GROUPS,'ineligible'),rotation=30,fontsize=7);axes[1].set_title('NATIVE rows / LETTER columns')
    for (y,x),value in np.ndenumerate(matrix):axes[1].text(x,y,str(value),ha='center',va='center',fontsize=8)
    save(fig,'native_entropy_and_protocol_bridge')


def analyze(root,dataset,replicates=10000):
    root=Path(root);paths={m:root/dataset/m for m in config.MODELS}
    peer={}
    for m,directory in paths.items():
        path=directory/'experiment_report.json'
        peer[m]=json.loads(path.read_text(encoding='utf-8')).get('status') if path.exists() else 'NOT_FINISHED'
    if any(s!='EXTRACTION_PASS' for s in peer.values()):return dict(status='PENDING_PEER',dataset=dataset,peers=peer)
    directory=root/dataset/'analysis'
    with storage.output_lock(directory):
        lc,catalog,loop=storage.read_complete(paths['loop']);fc,other,full=storage.read_complete(paths['full'])
        from . import source_compat, reuse
        source_audit=source_compat.check(dict(loop=lc['source_sha256'],full=fc['source_sha256']))
        if len(catalog)!=config.ROWS[dataset] or catalog!=other:
            raise ValueError('paired all-question catalog differs')
        for key in ('dataset','protocol','initial_checkpoint_sha256','catalog_sha256','assets','prompts_sha256','tokenizer','text_config','whisper_config','feature_extractor_config'):
            left,right=lc[key],fc[key]
            if key in ('text_config','whisper_config','feature_extractor_config'):
                left,right=reuse.serialized_config(left),reuse.serialized_config(right)
            if left!=right:raise ValueError('paired model/data/protocol mismatch: '+key)
        identity=dict(schema=1,dataset=dataset,checkpoint_sha256={m:c['checkpoint_sha256'] for m,c in (('loop',lc),('full',fc))},
            source_sha256=source_audit['analysis_source_sha256'],extraction_sources=source_audit['extraction_sources'],
            catalog_sha256=lc['catalog_sha256'],prompts_sha256=lc['prompts_sha256'],
            bootstrap=replicates,seed=1234,analysis='boundary_only_real_final_layer_outputs')
        storage.claim_output(directory,identity)
        items=paired(catalog,loop,full)
        overall,descriptive,clusters,letter_descriptive=summaries(items,replicates)
        counts={g:sum(r['native_group']==g for r in items) for g in GROUPS}
        if sum(counts.values())!=len(catalog):raise ValueError('native four groups do not cover full cohort')
        lcorr=counts['both_correct']+counts['loop_only'];fcorr=counts['both_correct']+counts['full_only']
        if lcorr!=sum(r['native_score']['correct'] for r in loop) or fcorr!=sum(r['native_score']['correct'] for r in full):
            raise ValueError('four-group score identities differ')
        cross={g:{h:sum(r['native_group']==g and r['letter_group']==h for r in items) for h in (*GROUPS,'ineligible')} for g in GROUPS}
        transitions={}
        for left,right in (('T1','T2'),('T2','T3')):
            values=[(r['protocols']['letter']['exits'][left]['correct_label'],r['protocols']['letter']['exits'][right]['correct_label']) for r in loop]
            transitions[left+'_to_'+right]={name:sum(a==x and b==y for a,b in values if a is not None and b is not None)
                for name,x,y in (('wrong_wrong',False,False),('wrong_right',False,True),('right_wrong',True,False),('right_right',True,True))}
        states=state_summaries(loop,items)
        cases={}
        for row,item in sorted(zip(loop,items),key=lambda v:v[1]['id']):
            values=[row['protocols']['letter']['exits']['T'+str(t)]['correct_label'] for t in (1,2,3)]
            pattern=''.join('NA' if v is None else 'R' if v else 'W' for v in values)
            if len(cases.setdefault(pattern,[]))<5:cases[pattern].append(item['id'])
        write_csv(directory/'paired_questions.csv',items)
        common.write_json(directory/'paired_questions.json',items)
        common.write_json(directory/'boundary_statistics.json',states)
        common.write_json(directory/'case_ids.json',cases)
        science=[json.loads((p/'experiment_report.json').read_text(encoding='utf-8'))['scientific_status'] for p in paths.values()]
        report=dict(status='ANALYSIS_COMPLETE',dataset=dataset,rows=len(items),gold_available=sum(bool(r['gold_slots']) for r in catalog),
            native=dict(loop_correct=lcorr,full_correct=fcorr,groups=counts,accuracy_difference=(lcorr-fcorr)/len(items),
                disagreement_rate=(counts['loop_only']+counts['full_only'])/len(items)),
            source_compatibility=source_audit,overall_metrics=overall,by_native_group=descriptive,by_letter_group=letter_descriptive,
            by_original_fields=subgroup_statistics(items),
            letter_groups={g:sum(r['letter_group']==g for r in items) for g in (*GROUPS,'ineligible')},path_cluster_sensitivity=clusters,
            native_letter_bridge=cross,letter_transitions=transitions,
            scientific_status='REVIEW_REQUIRED' if 'REVIEW_REQUIRED' in science else 'DESCRIPTIVE_RESULTS_READY',
            interpretation=['fixed final weights; T1/T2 are not independently trained models',
                'letter readout accuracy is forced original-slot selection, not full-answer greedy accuracy',
                'native groups use unchanged dataset scorers; no GT rows are dropped from native denominators',
                'outcome-selected group intervals are descriptive and pointwise; no causal mediation claim',
                'ADQA includes MMAR sources; datasets are not assumed independent'])
        plots(directory,dataset,items,overall,states,transitions,cross)
        common.write_json(directory/'analysis_report.json',report)
        return dict(status=report['status'],dataset=dataset,rows=len(items),scientific_status=report['scientific_status'],report=str(directory/'analysis_report.json'))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--dataset',choices=('all',*config.ROWS),default='all');a=p.parse_args(argv)
    results=[]
    for task in config.ROWS if a.dataset=='all' else (a.dataset,):
        try:results.append(analyze(a.output_root,task))
        except Exception as exc:
            import traceback
            result=dict(status='FAILED',dataset=task,error=repr(exc),traceback=traceback.format_exc());results.append(result)
            common.write_json(a.output_root/task/f'analysis-failure-{__import__("time").time_ns()}.json',result)
    print(json.dumps(results,ensure_ascii=False),flush=True)
    return int(any(r['status']!='ANALYSIS_COMPLETE' for r in results))


if __name__=='__main__':raise SystemExit(main())
