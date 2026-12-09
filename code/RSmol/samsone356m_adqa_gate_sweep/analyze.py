"""CPU-only paired five-point curves; reproducible tables with pointwise intervals."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis.analyze import bootstrap
from . import config, storage

FIELDS=('correct_label','gold_probability','margin','slot_entropy_normalized','gold_group_nll','label_mass',
        'full_vocab_entropy','semantic_entropy_normalized','full_gold_probability','empty_slot_probability')
PLOT_FIELDS=FIELDS[:6]
TITLES=('Label accuracy','Gold-group probability','Gold margin (logits)',
        'Normalized option entropy','Gold-group NLL (nats)','Full-vocab label mass')
GROUPS=('both_correct','repair','harm','both_wrong')


def outcome(base,current):
    return ('both_correct' if current else 'harm') if base else ('repair' if current else 'both_wrong')


def table(catalog,records):
    if len(records)!=len(catalog)*10:raise ValueError('complete paired condition coverage required')
    lookup={(r['row_index'],r['protocol'],r['condition']):r['result'] for r in records}
    if len(lookup)!=len(records):raise ValueError('duplicate condition')
    result=[]
    for row in catalog:
        i=row['row_index']
        for p in config.PROTOCOLS:
            base=lookup[(i,p,'learned')]['metrics']
            for c in config.CONDITIONS:
                item=lookup[(i,p,c)];m=item['metrics']
                result.append(dict(id=row['id'],row_index=i,protocol=p,condition=c,
                    formula=config.FORMULAS[config.CONDITIONS.index(c)],audio_relative=row['audio_relative'],
                    gold_slots=json.dumps(row['gold_slots']),slot_count=len(row['choices']),
                    duplicate_choices=len(row['semantic_groups'])!=len(row['choices']),
                    gold_group='all original slots whose normalized choice text equals GT',
                    group_vs_learned=outcome(base['correct_label'],m['correct_label']),label_top1=m['label_top1'],
                    **{f:m[f] for f in FIELDS},**{'delta_'+f:float(m[f])-float(base[f]) for f in FIELDS},
                    **{'gate_mean_'+r:item['gate'][r]['mean'] for r in ('all','without_sep','readout','audio')}))
    return result


def statistics(items,replicates=10000):
    result={}
    for p in config.PROTOCOLS:
        selected=[r for r in items if r['protocol']==p]
        names=[(c,f) for c in config.CONDITIONS for f in FIELDS]
        rows={c:[r for r in selected if r['condition']==c] for c in config.CONDITIONS}
        n=len(rows['learned'])
        if not n or any([r['id'] for r in rows[c]]!=[r['id'] for r in rows['learned']] for c in config.CONDITIONS):
            raise ValueError('paired IDs differ')
        values=np.array([[rows[c][i][f] for c,f in names] for i in range(n)],dtype=np.float64)
        deltas=np.array([[rows[c][i]['delta_'+f] for c,f in names] for i in range(n)],dtype=np.float64)
        # Same seed, same question resamples for raw values and all differences.
        absolute=bootstrap(values,replicates,1234);paired=bootstrap(deltas,replicates,1234)
        conditions={}
        for j,c in enumerate(config.CONDITIONS):
            data=rows[c];groups={g:[r for r in data if r['group_vs_learned']==g] for g in GROUPS}
            conditions[c]=dict(formula=config.FORMULAS[j],n=n,
                metrics={f:absolute[names.index((c,f))] for f in FIELDS},
                paired_delta_vs_learned={f:paired[names.index((c,f))] for f in FIELDS},
                flips={g:len(v) for g,v in groups.items()},
                descriptive_groups={g:dict(n=len(v),mean_delta={f:float(np.mean([r['delta_'+f] for r in v])) if v else None
                    for f in FIELDS}) for g,v in groups.items()},
                effective_gate={region:dict(mean=float(np.mean([r['gate_mean_'+region] for r in data])),
                    per_question_q05_median_q95=np.quantile([r['gate_mean_'+region] for r in data],[.05,.5,.95]).tolist())
                    for region in ('all','without_sep','readout','audio')})
        result[p]=dict(n=n,conditions=conditions,
            interpretation='forced letter choice under this prompt; NATIVE is not native free-generation score',
            group_interpretation='descriptive groups selected by learned and intervened outcomes; no causal subgroup generalization')
    return result


def write_csv(path,rows):
    if not rows:raise ValueError('empty export')
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


def figures(folder,stats,replicates=10000):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(5);labels=('0','0.5 G₃','G₃','G₃+0.5(1−G₃)','1');files=[]
    def save(fig,name):
        for ext in ('png','svg'):
            path=folder/(name+'.'+ext);fig.savefig(path,dpi=160,bbox_inches='tight');files.append(path.name)
        plt.close(fig)
    for p in config.PROTOCOLS:
        for delta in (False,True):
            fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
            for ax,f,title in zip(axes.flat,PLOT_FIELDS,TITLES):
                data=[stats[p]['conditions'][c]['paired_delta_vs_learned' if delta else 'metrics'][f] for c in config.CONDITIONS]
                y=np.array([d['mean'] for d in data]);ci=np.array([d['ci95'] for d in data])
                ax.plot(x,y,'o-',color='#24758c');ax.fill_between(x,ci[:,0],ci[:,1],alpha=.18,color='#24758c')
                if delta:ax.axhline(0,color='gray',lw=.8)
                ax.axvline(2,color='gray',ls=':',lw=.8);ax.set_xticks(x,labels,rotation=12,fontsize=8)
                ax.set_title(('Δ ' if delta else '')+title);ax.grid(axis='y',alpha=.2)
            fig.suptitle(f'ADQA / {p.upper()} / N={stats[p]["n"]} / '+('paired changes from learned G₃' if delta else 'real final coda readouts')+
                f'\n{replicates:,} question-paired bootstrap, pointwise 95% CI; x = ordered interventions, not scalar gate values',fontsize=12)
            save(fig,p+('_paired_deltas' if delta else '_curves'))
        fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
        for ax,region in zip(axes,('all','readout')):
            data=[stats[p]['conditions'][c]['effective_gate'][region] for c in config.CONDITIONS]
            ax.plot(x,[d['mean'] for d in data],'o-',label='mean across questions')
            q=np.array([d['per_question_q05_median_q95'] for d in data])
            ax.fill_between(x,q[:,0],q[:,2],alpha=.15,label='5–95% of question means (not CI)')
            ax.set_xticks(x,labels,rotation=12,fontsize=9);ax.set_ylim(0,1);ax.set_title(region+' effective gate')
            ax.set_ylabel('elementwise gate averaged within question');ax.legend(fontsize=8)
        fig.suptitle('ADQA / '+p.upper()+' / actual tensor gate summaries');save(fig,p+'_effective_gate')
    return files


def analyze(directory,replicates=10000):
    directory=Path(directory)
    with storage.output_lock(directory):
        extraction=json.loads((directory/'experiment_report.json').read_text(encoding='utf-8'))
        if extraction.get('status')!='EXTRACTION_PASS':raise ValueError('successful extraction required')
        binding,catalog,records=storage.load(directory)
        items=table(catalog,records);stats=statistics(items,replicates)
        folder=directory/'analysis';folder.mkdir(exist_ok=True)
        write_csv(folder/'per_question.csv',items)
        common.write_json(folder/'summary.json',stats)
        flat=[]
        for p in config.PROTOCOLS:
            for c in config.CONDITIONS:
                for f in FIELDS:
                    s=stats[p]['conditions'][c];a=s['metrics'][f];d=s['paired_delta_vs_learned'][f]
                    flat.append(dict(protocol=p,condition=c,formula=s['formula'],metric=f,n=a['n'],mean=a['mean'],
                        ci_low=a['ci95'][0],ci_high=a['ci95'][1],delta_vs_learned=d['mean'],
                        delta_ci_low=d['ci95'][0],delta_ci_high=d['ci95'][1],**s['flips']))
        write_csv(folder/'curve_metrics.csv',flat)
        names=figures(folder,stats,replicates);diagnostics=storage.diagnostic_disagreements(records)
        report=dict(status='ANALYSIS_COMPLETE',scientific_status='REVIEW_REQUIRED' if diagnostics else 'READY_FOR_INTERPRETATION',
            rows=len(catalog),conditions=len(records),protocols=list(config.PROTOCOLS),
            source_sha256=binding['source_sha256'],checkpoint_sha256=binding['checkpoint_sha256'],
            condition_formulas=dict(zip(config.CONDITIONS,config.FORMULAS)),
            bootstrap=dict(replicates=replicates,seed=1234,unit='question',confidence='pointwise 95%; paired vs learned',
                multiplicity='exploratory; no simultaneous coverage or test-set-selected optimum generalization'),
            diagnostics=diagnostics,figures=names,
            metric_notes=dict(accuracy='argmax over all original option-letter slots, including empty; any gold slot counts',
                gold='normalized exact GT-equivalent original slots; probability sums all gold slots',
                entropy='slot entropy/log(original slot count); full-vocab entropy separately in nats',
                nll='conditional gold-group NLL, stable logsumexp over labels; nats',
                native='native prompt only, not free-generation official accuracy'),
            outputs=['per_question.csv','curve_metrics.csv','summary.json',*names])
        common.write_json(folder/'analysis_report.json',report)
        return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE/'adqa/loop')
    a=p.parse_args(argv);print(json.dumps(analyze(a.output_dir),ensure_ascii=False),flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
