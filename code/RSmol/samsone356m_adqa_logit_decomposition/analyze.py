"""Bounded-memory CPU analysis, four corners, symmetric effects and one shared paired bootstrap."""
import csv
import json
import math
import numpy as np
from samsone_stage1 import common
from . import config,arguments,results,metrics

EXIT_FIELDS=(*metrics.CONDITIONAL,'nll_full_vocab','label_mass','log_label_mass','leakage_nll',
             'vocab_entropy','vocab_raw_norm','vocab_centered_norm','option_centered_norm','option_centered_rms')
EFFECT_FIELDS=('actual_delta','radius_only','direction_only','radius_shapley','direction_shapley','interaction')


def distribution(values):
    x=np.array([float(v) for v in values if v is not None and math.isfinite(float(v))],dtype=float)
    if not len(x):return dict(n=0,mean=None,quantiles=None)
    return dict(n=len(x),mean=float(x.mean()),quantiles={str(q):float(np.quantile(x,q)) for q in (0,.01,.05,.25,.5,.75,.95,.99,1)})


def bootstrap(matrix,repeats,seed=config.SEED):
    x=np.asarray(matrix,dtype=float);valid=np.isfinite(x);values=np.where(valid,x,0.)
    count=valid.sum(0);mean=np.divide(values.sum(0),count,out=np.full(x.shape[1],np.nan),where=count>0)
    rng=np.random.default_rng(seed);rep=np.full((repeats,x.shape[1]),np.nan)
    for start in range(0,repeats,128):
        size=min(128,repeats-start);indices=rng.integers(0,len(x),size=(size,len(x)))
        weights=np.stack([np.bincount(i,minlength=len(x)) for i in indices]).astype(float)
        denominator=weights@valid.astype(float);numerator=weights@values
        rep[start:start+size]=np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)
    out=[]
    for j in range(x.shape[1]):
        v=rep[:,j];v=v[np.isfinite(v)]
        out.append(dict(n=int(count[j]),mean=float(mean[j]) if count[j] else None,
            ci95=np.quantile(v,[.025,.975]).tolist() if len(v) else None,bootstrap_defined=int(len(v))))
    return out


def write_csv(path,rows):
    if not rows:raise ValueError('empty analysis table')
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def flatten(record,tr):
    g=tr['geometry'];row=dict(id=record['id'],row_index=record['row_index'],pair=tr['pair'],k=tr['k'],
        source_correct=tr['source_correct'],target_correct=tr['target_correct'],outcome=tr['outcome'],decision_group=tr['decision_group'],top1_changed=tr['top1_changed'],ranking_changed=tr['ranking_changed'],
        source_winner_probability_delta=tr['source_winner_probability_delta'],max_probability_delta=tr['max_probability_delta'],
        **g,**tr['leakage'])
    for corner in ('ss','ts','st','tt'):
        for key in metrics.CONDITIONAL:row[f'{corner}_{key}']=tr['corners'][corner][key] if tr['corners'][corner] is not None else None
    for key in metrics.CONDITIONAL:
        effect=tr['effects'].get(key)
        for field in (*EFFECT_FIELDS,'shapley_sum_error','corner_sum_error'):row[f'{key}_{field}']=effect[field] if effect else None
    for space in ('raw','centered'):
        for field in ('radius_ratio','cosine','alpha','relative_residual'):row[f'vocab_{space}_{field}']=tr['vocabulary_geometry'][space][field]
    return row


def group_summary(rows):
    counts={};n=len(rows)
    for key in ('projection_group','scale_group','outcome','decision_group'):
        groups={}
        for name in dict.fromkeys(r[key] for r in rows):
            selected=[r for r in rows if r[key]==name]
            groups[name]=dict(n=len(selected),fraction=len(selected)/n,source_accuracy=float(np.mean([r['source_correct'] for r in selected])),
                target_accuracy=float(np.mean([r['target_correct'] for r in selected])),
                accuracy_delta=float(np.mean([int(r['target_correct'])-int(r['source_correct']) for r in selected])),
                top1_changed=sum(r['top1_changed'] for r in selected),radius_ratio=distribution([r['radius_ratio'] for r in selected]),
                cosine=distribution([r['cosine'] for r in selected]),nll_delta=distribution([r['nll_conditional_delta'] for r in selected]),
                source_winner_probability_delta=distribution([r['source_winner_probability_delta'] for r in selected]),
                max_probability_delta=distribution([r['max_probability_delta'] for r in selected]))
        counts[key]=groups
    cross=[]
    for group in dict.fromkeys(r['projection_group'] for r in rows):
        for scale in ('expanded','contracted','unchanged'):
            selected=[r for r in rows if r['projection_group']==group and r['scale_group']==scale]
            cross.append(dict(projection_group=group,scale_group=scale,n=len(selected),fraction=len(selected)/n,
                accuracy_delta=float(np.mean([int(r['target_correct'])-int(r['source_correct']) for r in selected])) if selected else None))
    counts['projection_by_scale']=cross
    counts['by_option_count']={str(k):dict(n=sum(r['k']==k for r in rows),geometry_cosine=distribution([r['cosine'] for r in rows if r['k']==k])) for k in sorted({r['k'] for r in rows})}
    return counts


def analyze(a):
    binding,manifest,raw,worker=results.collect(a.output_dir)
    folder=a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed{config.SEED}';folder.mkdir(parents=True,exist_ok=True)
    exit_rows=[];pair_rows={f'T{s}_to_T{t}':[] for s,t in config.PAIRS};checks=dict(max_nll_identity_error=0.,max_leakage_delta_identity_error=0.,max_shapley_sum_error=0.,max_corner_sum_error=0.,max_sin_identity_error=0.,max_saved_metric_recompute_error=0.,saved_top1_equal=True)
    with (folder/'per_question_transitions.jsonl').open('w',encoding='utf-8',newline='\n') as transitions:
        for record,row,z,recomputed in results.iterate(a.output_dir,binding,manifest,raw):
            checks['max_saved_metric_recompute_error']=max(checks['max_saved_metric_recompute_error'],recomputed['max_abs_metric_error'])
            checks['saved_top1_equal']=checks['saved_top1_equal'] and recomputed['top1_equal']
            q=metrics.question(z,record)
            for name,e in q['exits'].items():
                exit_rows.append(dict(id=record['id'],row_index=record['row_index'],exit=name,k=len(e['valid_slots']),
                    **{k:json.dumps(v) if isinstance(v,list) else v for k,v in e.items()}))
                checks['max_nll_identity_error']=max(checks['max_nll_identity_error'],abs(e['nll_identity_error']))
            for name,tr in q['transitions'].items():
                pair_rows[name].append(flatten(record,tr))
                checks['max_leakage_delta_identity_error']=max(checks['max_leakage_delta_identity_error'],abs(tr['leakage']['delta_identity_error']))
                if tr['geometry']['defined']:checks['max_sin_identity_error']=max(checks['max_sin_identity_error'],abs(tr['geometry']['sin_identity_error']))
                for e in tr['effects'].values():
                    if e:
                        checks['max_shapley_sum_error']=max(checks['max_shapley_sum_error'],abs(e['shapley_sum_error']))
                        checks['max_corner_sum_error']=max(checks['max_corner_sum_error'],abs(e['corner_sum_error']))
                transitions.write(json.dumps(dict(id=record['id'],row_index=record['row_index'],**tr),allow_nan=False)+'\n')
    write_csv(folder/'exit_metrics.csv',exit_rows)
    write_csv(folder/'transition_metrics.csv',[r for rows in pair_rows.values() for r in rows])
    # All numerical intervals share the same sampled question weights. Undefined
    # directions have per-column explicit valid counts; no epsilon or imputation.
    columns={};by_exit={}
    for name in config.EXITS:
        rows=[r for r in exit_rows if r['exit']==name];by_exit[name]=rows
        for field in EXIT_FIELDS:columns[f'{name}/{field}']=[r[field] for r in rows]
    for name,rows in pair_rows.items():
        for field in ('radius_ratio','cosine','alpha','relative_residual','nll_full_delta','nll_conditional_delta','leakage_delta','label_mass_delta','source_winner_probability_delta','max_probability_delta'):
            columns[f'{name}/{field}']=[r[field] for r in rows]
        for metric in metrics.CONDITIONAL:
            for field in EFFECT_FIELDS:columns[f'{name}/{metric}/{field}']=[r[f'{metric}_{field}'] for r in rows]
        for corner in ('ss','ts','st','tt'):
            for metric in metrics.CONDITIONAL:columns[f'{name}/corner/{corner}/{metric}']=[r[f'{corner}_{metric}'] for r in rows]
        for metric in metrics.CONDITIONAL:
            columns[f'{name}/all_{metric}_delta']=[float(r[f'tt_{metric}'])-float(r[f'ss_{metric}']) if r[f'tt_{metric}'] is not None and r[f'ss_{metric}'] is not None else None for r in rows]
    matrix=np.array([[np.nan if x is None else float(x) for x in values] for values in columns.values()],dtype=float).T
    intervals=dict(zip(columns,bootstrap(matrix,a.bootstrap_repeats)))
    summary=dict(status='PASS',scientific_status=worker['scientific_status'] if checks['saved_top1_equal'] else 'REVIEW_REQUIRED',rows=len(raw),exits=3*len(raw),
        protocol=binding['protocol'],experiment_sha256=common.sha(binding),source_sha256=binding['source_sha256'],
        bootstrap=dict(repeats=a.bootstrap_repeats,seed=config.SEED,unit='question_paired',interval='pointwise95percent',simultaneous=False),
        intervals=intervals,exits_summary={},transitions_summary={},identity_diagnostics=checks,
        limitations=['Post-hoc distribution decomposition is not a causal decomposition of network computation.',
            'Symmetric radius+direction already include half the interaction each; never add interaction again.',
            'Only actual exits have full-vocabulary NLL; counterfactual corners define conditional option distributions.',
            'Nonpositive alpha does not imply top1 reversal; positive alpha<=1 does not imply total norm shrink.',
            'Two-option centered cosine is degenerate +/-1; inspect signed gaps and top1 changes.',
            'Zero centered norm leaves cross-corners and Shapley undefined; raw endpoints remain available.',
            'Groups use observed transitions, are descriptive and do not establish causal subgroups.',
            'No official free-generation score or complete answer likelihood.'])
    for name,rows in by_exit.items():
        summary['exits_summary'][name]=dict(correct=sum(r['correct'] for r in rows),
            label_mass=distribution([r['label_mass'] for r in rows]),
            fraction_label_mass_below99=float(np.mean([r['label_mass']<.99 for r in rows])),
            fraction_label_mass_below95=float(np.mean([r['label_mass']<.95 for r in rows])),
            metrics={field:intervals[f'{name}/{field}'] for field in EXIT_FIELDS})
    for name,rows in pair_rows.items():
        summary['transitions_summary'][name]=dict(groups=group_summary(rows),defined=sum(r['defined'] for r in rows),
            correct_to_wrong=sum(r['outcome']=='correct_to_wrong' for r in rows),wrong_to_correct=sum(r['outcome']=='wrong_to_correct' for r in rows),
            top1_changed=sum(r['top1_changed'] for r in rows),ranking_changed=sum(r['ranking_changed'] for r in rows),
            distributions={field:distribution([r[field] for r in rows]) for field in ('radius_ratio','cosine','alpha','relative_residual')})
    boot_rows=[dict(statistic=k,n=v['n'],mean=v['mean'],ci_low=v['ci95'][0] if v['ci95'] else None,ci_high=v['ci95'][1] if v['ci95'] else None) for k,v in intervals.items()]
    write_csv(folder/'summary_metrics.csv',boot_rows)
    common.write_json(folder/'projection_groups.json',{k:v['groups'] for k,v in summary['transitions_summary'].items()})
    try:
        from .plot import plot
        summary['plots']=plot(folder,summary,pair_rows)
    except ImportError as exc:summary.update(status='PASS_NUMERIC_PLOTS_UNAVAILABLE',plots=[],plot_error=repr(exc))
    common.write_json(folder/'summary.json',summary)
    return summary


def main(argv=None):
    from .storage import output_lock
    a=arguments.parse(argv)
    with output_lock(a.output_dir):summary=analyze(a)
    print(json.dumps(dict(status=summary['status'],rows=summary['rows'],plots=summary['plots'])),flush=True)
    return 0 if summary['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
