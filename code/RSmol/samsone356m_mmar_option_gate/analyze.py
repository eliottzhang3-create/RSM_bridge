"""All-question paired contrasts, three real exits and diagnostic late-gate interaction."""
import json
import itertools
import numpy as np
from samsone_stage1 import common
from samsone356m_adqa_logit_decomposition.analyze import bootstrap,distribution,write_csv
from . import config,arguments,results

FIELDS=('correct','gold_probability','nll_conditional','nll_full_vocab','entropy_normalized','label_mass','margin_top1','margin_set','max_probability')


def flips(before,after):
    a=np.array([r['correct'] for r in before],dtype=bool);b=np.array([r['correct'] for r in after],dtype=bool)
    return dict(correct_to_correct=int((a&b).sum()),correct_to_wrong=int((a&~b).sum()),
        wrong_to_correct=int((~a&b).sum()),wrong_to_wrong=int((~a&~b).sum()),
        prediction_changed=sum(x['predicted_slot']!=y['predicted_slot'] for x,y in zip(before,after)))


def late_interaction(table,exit_name,field):
    return np.array([float(a[field])-float(b[field])-float(c[field])+float(d[field])
        for a,b,c,d in zip(table['keep_1'][exit_name],table['keep_13'][exit_name],table['keep_12'][exit_name],table['baseline'][exit_name])])


def analyze(a):
    binding,manifest,raw,worker=results.collect(a.output_dir);records=manifest['records'];n=len(records)
    folder=a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed{config.SEED}';folder.mkdir(parents=True,exist_ok=True)
    conditions=config.conditions();table={c['id']:{e:[] for e in config.EXITS} for c in conditions}
    gate={c['id']:{t:[] for t in (1,2,3)} for c in conditions};exit_rows=[];paired=[];interactions=[]
    checks=dict(max_saved_metric_recompute_error=0.,max_nll_identity_error=0.,saved_top1_equal=True)
    for record,row,exits,recomputed in results.iterate(a.output_dir,binding,manifest,raw):
        cid=row['condition']['id'];checks['max_saved_metric_recompute_error']=max(checks['max_saved_metric_recompute_error'],recomputed['max_abs_metric_error'])
        checks['saved_top1_equal']&=recomputed['top1_equal']
        for e,value in exits.items():
            table[cid][e].append(value)
            checks['max_nll_identity_error']=max(checks['max_nll_identity_error'],abs(value['nll_identity_error']))
            exit_rows.append(dict(id=record['id'],row_index=record['row_index'],group=record['group'],condition=cid,exit=e,
                **{k:json.dumps(v) if isinstance(v,list) else v for k,v in value.items()}))
        for g in row['audit']['gate_audits']:gate[cid][g['pass_index']].append(g)
    if any(len(values)!=n for exits in table.values() for values in exits.values()):raise ValueError('unpaired analysis coverage')
    columns={};comparisons={};groups={};transitions={};category_rows=[]
    for cid,exits in table.items():
        for e,values in exits.items():
            for field in FIELDS:columns[f'mean/{cid}/{e}/{field}']=[r[field] for r in values]
        transitions[cid]={}
        for s,t in (('T1','T2'),('T2','T3'),('T1','T3')):
            transitions[cid][s+'_to_'+t]=flips(exits[s],exits[t])
        if cid=='baseline':continue
        comparisons[cid]={}
        for e in config.EXITS:
            base,current=table['baseline'][e],exits[e];comparisons[cid][e]=flips(base,current)
            for field in FIELDS:columns[f'delta/{cid}/{e}/{field}']=[float(y[field])-float(x[field]) for x,y in zip(base,current)]
            for i,(x,y) in enumerate(zip(base,current)):
                paired.append(dict(id=records[i]['id'],row_index=i,group=records[i]['group'],condition=cid,exit=e,
                    baseline_correct=x['correct'],condition_correct=y['correct'],baseline_prediction=x['predicted_slot'],condition_prediction=y['predicted_slot'],
                    prediction_changed=x['predicted_slot']!=y['predicted_slot'],
                    **{field+'_delta':float(y[field])-float(x[field]) for field in FIELDS}))
        groups[cid]={}
        for category in dict.fromkeys(r['group'] for r in records):
            indices=[i for i,r in enumerate(records) if r['group']==category];base=table['baseline']['T3'];current=exits['T3']
            data=dict(n=len(indices),baseline_correct=sum(base[i]['correct'] for i in indices),condition_correct=sum(current[i]['correct'] for i in indices))
            data.update(flips([base[i] for i in indices],[current[i] for i in indices]));groups[cid][category]=data
            category_rows.append(dict(condition=cid,group=category,**data))
            for field in FIELDS:
                columns[f'category_delta/{cid}/{category}/{field}']=[float(current[i][field])-float(base[i][field]) if i in indices else np.nan for i in range(n)]
        # Outcome strata describe the baseline; no stratum is used to select the run.
        for label,flag in (('baseline_correct',True),('baseline_wrong',False)):
            indices=[i for i,r in enumerate(table['baseline']['T3']) if r['correct']==flag]
            groups[cid][label]=dict(n=len(indices),**flips([table['baseline']['T3'][i] for i in indices],[exits['T3'][i] for i in indices]))
    same_count=[]
    for family in (('keep_1','keep_2','keep_3'),('keep_12','keep_13','keep_23')):
        for source,target in itertools.combinations(family,2):
            name=target+'_minus_'+source;before,after=table[source]['T3'],table[target]['T3']
            same_count.append(dict(name=name,source=source,target=target,**flips(before,after)))
            for field in FIELDS:columns[f'same_count/{name}/{field}']=[float(b[field])-float(c[field]) for c,b in zip(before,after)]
    for e in config.EXITS:
        values={field:late_interaction(table,e,field) for field in FIELDS}
        for field,x in values.items():columns[f'late_interaction/{e}/{field}']=x
        for i,record in enumerate(records):interactions.append(dict(id=record['id'],row_index=i,exit=e,**{field:float(x[i]) for field,x in values.items()}))
    intervals=dict(zip(columns,bootstrap(np.array(list(columns.values()),dtype=float).T,a.bootstrap_repeats)))
    condition_summary={}
    for c in conditions:
        cid=c['id'];condition_summary[cid]=dict(condition=c,exits={})
        for e,values in table[cid].items():
            condition_summary[cid]['exits'][e]=dict(correct=sum(r['correct'] for r in values),
                metrics={field:intervals[f'mean/{cid}/{e}/{field}'] for field in FIELDS},
                label_mass_distribution=distribution([r['label_mass'] for r in values]),
                fraction_label_mass_below99=float(np.mean([r['label_mass']<.99 for r in values])),
                fraction_label_mass_below95=float(np.mean([r['label_mass']<.95 for r in values])))
    gate_summary={cid:{str(t):dict(kept=values[0]['kept'],option_token_counts=distribution([r['option_tokens'] for r in values]),
        **{field:distribution([r[field] for r in values]) for field in ('raw_options_gate_mean','effective_options_gate_mean',
            'options_previous_norm','options_candidate_delta_norm','options_actual_delta_norm','options_relative_update')})
        for t,values in times.items()} for cid,times in gate.items()}
    gate_rows=[dict(id=record['id'],row_index=i,condition=cid,**g) for cid,times in gate.items() for t,values in times.items() for i,(record,g) in enumerate(zip(records,values))]
    summary=dict(status='PASS',scientific_status=worker['scientific_status'] if checks['saved_top1_equal'] else 'REVIEW_REQUIRED',
        rows=n,condition_records=len(raw),exits=3*len(raw),experiment_sha256=common.sha(binding),source_sha256=binding['source_sha256'],protocol=binding['protocol'],
        bootstrap=dict(repeats=a.bootstrap_repeats,seed=config.SEED,unit='question_paired',interval='pointwise95percent',simultaneous=False),
        intervals=intervals,conditions=condition_summary,paired_vs_baseline=comparisons,within_condition_transitions=transitions,
        descriptive_groups=groups,same_update_count=same_count,gate_summary=gate_summary,identity_diagnostics=checks,
        interaction=dict(formula='keep_1 - keep_13 - keep_12 + baseline',interpretation='late_G2_G3_suppression_2x2_on_G1_natural',
            metric_sign='positive raises metric; lower NLL/entropy is not automatically improved accuracy'),
        limitations=['Gate-boundary Options update bypass; all within-pass Options computation remains active.',
            'Other positions and later candidates/gates recompute on each intervened trajectory.',
            'Improvement supports harmful boundary updates, not by itself representational collapse or a training fix.',
            'T1/T2 reuse final-trained coda weights; not independently trained shallow models.',
            'Pointwise paired confidence intervals; no simultaneous or test-selected generalization claim.',
            'Category and baseline outcome groups are descriptive; all original995 questions ran.',
            'Native next-option-letter score, not full answer text likelihood or official free generation.'])
    write_csv(folder/'exit_metrics.csv',exit_rows);write_csv(folder/'paired_vs_baseline.csv',paired)
    write_csv(folder/'late_interaction.csv',interactions);write_csv(folder/'gate_updates.csv',gate_rows);write_csv(folder/'category_deltas.csv',category_rows)
    write_csv(folder/'summary_metrics.csv',[dict(statistic=k,n=v['n'],mean=v['mean'],ci_low=v['ci95'][0] if v['ci95'] else None,
        ci_high=v['ci95'][1] if v['ci95'] else None) for k,v in intervals.items()])
    try:
        from .plot import plot
        summary['plots']=plot(folder,summary)
    except ImportError as exc:summary.update(status='PASS_NUMERIC_PLOTS_UNAVAILABLE',plots=[],plot_error=repr(exc))
    common.write_json(folder/'summary.json',summary);return summary


def main(argv=None):
    from .storage import output_lock
    a=arguments.parse(argv)
    with output_lock(a.output_dir):summary=analyze(a)
    print(json.dumps(dict(status=summary['status'],rows=summary['rows'],condition_records=summary['condition_records'],plots=summary['plots'])),flush=True)
    return 0 if summary['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
