"""Fixed selected-cohort recovery, same-exit genuine repairs, retention and matched budgets."""
import csv
import json
import numpy as np
from samsone_stage1 import common
from samsone356m_adqa_logit_decomposition.analyze import bootstrap,distribution
from samsone356m_mmar_option_gate.analyze import flips
from . import config,arguments,results

FIELDS=('correct','gold_probability','nll_conditional','nll_full_vocab','entropy_normalized','label_mass','margin_top1','margin_set','max_probability')
STATE_FIELDS=('relative_delta_to_silent','cosine_to_silent','distance_to_normal_norm','normal_distance_over_silent_normal_gap')


def write_csv(path,rows,empty_fields=('id','row_index','condition','exit')):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else list(empty_fields));writer.writeheader();writer.writerows(rows)


def intervals(columns,n,repeats):
    if not n:return {k:dict(n=0,mean=None,ci95=None,bootstrap_defined=0) for k in columns}
    matrix=np.array([[np.nan if v is None else float(v) for v in x] for x in columns.values()],dtype=float).T
    return dict(zip(columns,bootstrap(matrix,repeats)))


def recovery(before,after):
    if len(before)!=len(after):raise ValueError('unpaired recovery records')
    f=flips(before,after);n=len(before);wrong=sum(not v['correct'] for v in before);right=n-wrong
    return dict(n=n,silent_correct=right,silent_wrong=wrong,patched_correct=sum(v['correct'] for v in after),
        fixed_cohort_accuracy=sum(v['correct'] for v in after)/n if n else None,
        genuine_repair_denominator=wrong,genuine_repair_rate=f['wrong_to_correct']/wrong if wrong else None,
        harm_denominator=right,harm_rate=f['correct_to_wrong']/right if right else None,**f)


def analyze(a):
    binding,manifest,raw,worker=results.collect(a.output_dir);records=manifest['records'];n=worker['selected']
    folder=a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed{config.SEED}';folder.mkdir(parents=True,exist_ok=True)
    full={name:[] for name in config.BASE_NAMES};selected={name:[] for name in config.names(True)};selected_records=[]
    state={c['id']:{e:[] for e in c['exits']} for c in config.conditions()}
    exits_csv=[];states_csv=[];gates_csv=[];selected_rows=[]
    checks=dict(saved_top1_equal=True,max_saved_metric_recompute_error=0.,max_nll_identity_error=0.,max_restored_audio_donor_error=0.)
    for record,row,exits,recomputed in results.iterate(a.output_dir,binding,manifest,raw):
        checks['saved_top1_equal']&=recomputed['top1_equal'];checks['max_saved_metric_recompute_error']=max(checks['max_saved_metric_recompute_error'],recomputed['max_abs_metric_error'])
        for name in config.BASE_NAMES:full[name].append(exits[name])
        for name,value in exits.items():
            checks['max_nll_identity_error']=max(checks['max_nll_identity_error'],abs(value['nll_identity_error']))
            exits_csv.append(dict(id=record['id'],row_index=record['row_index'],group=record['group'],eligible=row['eligible'],selected_index=row['selected_index'],condition_exit=name,
                **{k:json.dumps(v) if isinstance(v,list) else v for k,v in value.items()}))
        if not row['eligible']:continue
        selected_records.append(record);selected_rows.append(row)
        for name,value in exits.items():selected[name].append(value)
        for c in config.conditions():
            audit=row['audits'][c['id']]
            for g in audit['gate_audits']:gates_csv.append(dict(id=record['id'],row_index=record['row_index'],condition=c['id'],**g))
            for e,s in audit['state_comparisons'].items():
                state[c['id']][e].append(s)
                checks['max_restored_audio_donor_error']=max(checks['max_restored_audio_donor_error'],s['audio_matches_donor']['max_abs_error'])
                for region in ('audio','options','answer_readout'):
                    states_csv.append(dict(id=record['id'],row_index=record['row_index'],condition=c['id'],exit=e,region=region,**s[region]))
    if len(selected_records)!=n or any(len(v)!=n for v in selected.values()):raise ValueError('selected coverage differs')
    base_cols={f'full/{name}/{f}':[v[f] for v in values] for name,values in full.items() for f in FIELDS}
    base_ci=intervals(base_cols,len(records),a.bootstrap_repeats)
    columns={f'mean/{name}/{f}':[v[f] for v in values] for name,values in selected.items() for f in FIELDS}
    repair_summary={};paired_rows=[];category_summary={}
    for c in config.conditions():
        repair_summary[c['id']]={}
        for e in c['exits']:
            key=c['id']+'_'+e;before=selected['silent_'+e];after=selected[key]
            repair_summary[c['id']][e]=recovery(before,after)
            columns[f'repair/{key}']=[float(b['correct']) if not s['correct'] else None for s,b in zip(before,after)]
            columns[f'harm/{key}']=[float(not b['correct']) if s['correct'] else None for s,b in zip(before,after)]
            for f in FIELDS:
                columns[f'delta_silent/{key}/{f}']=[float(b[f])-float(s[f]) for s,b in zip(before,after)]
                columns[f'delta_normal/{key}/{f}']=[float(b[f])-float(s[f]) for s,b in zip(selected['normal_'+e],after)]
            for i,(s,b) in enumerate(zip(before,after)):
                paired_rows.append(dict(id=selected_records[i]['id'],row_index=selected_records[i]['row_index'],condition=c['id'],exit=e,
                    silent_correct=s['correct'],patched_correct=b['correct'],silent_prediction=s['predicted_slot'],patched_prediction=b['predicted_slot'],
                    **{f+'_delta':float(b[f])-float(s[f]) for f in FIELDS}))
            for region in ('options','answer_readout','audio'):
                for f in STATE_FIELDS:columns[f'state/{key}/{region}/{f}']=[v[region][f] for v in state[c['id']][e]]
        category_summary[c['id']]={}
        for group in dict.fromkeys(r['group'] for r in records):
            chosen=[i for i,r in enumerate(selected_records) if r['group']==group]
            before=[selected['silent_T3'][i] for i in chosen];after=[selected[c['id']+'_T3'][i] for i in chosen]
            category_summary[c['id']][group]=recovery(before,after)
            columns[f'category/{c["id"]}/{group}']=[float(v['correct']) if i in chosen else None for i,v in enumerate(selected[c['id']+'_T3'])]
    contrasts={
        'final_R2_minus_R1':('R1_T3','R2_T3'),'final_R3_minus_R1':('R1_T3','R3_T3'),'final_R3_minus_R2':('R2_T3','R3_T3'),
        'one_pass_R2_minus_R1':('R1_T1','R2_T2'),'one_pass_R3_minus_R1':('R1_T1','R3_T3'),'one_pass_R3_minus_R2':('R2_T2','R3_T3'),
        'two_pass_R2_minus_R1':('R1_T2','R2_T3'),
        **{c+'_minus_tail':('R_tail_T3',c+'_T3') for c in ('R1','R2','R3')}}
    for name,(source,target) in contrasts.items():
        for f in FIELDS:columns[f'contrast/{name}/{f}']=[float(b[f])-float(s[f]) for s,b in zip(selected[source],selected[target])]
    transitions={};transition_rows=[]
    for mode,stages in (('normal',(1,2,3)),('silent',(1,2,3)),('R1',(1,2,3)),('R2',(2,3))):
        for s,t in zip(stages,stages[1:]):
            name=f'{mode}_T{s}_to_T{t}';before,after=selected[f'{mode}_T{s}'],selected[f'{mode}_T{t}']
            transitions[name]=dict(n=n,**flips(before,after))
            for i,(x,y) in enumerate(zip(before,after)):
                transition_rows.append(dict(id=selected_records[i]['id'],row_index=selected_records[i]['row_index'],transition=name,
                    source_correct=x['correct'],target_correct=y['correct'],source_prediction=x['predicted_slot'],target_prediction=y['predicted_slot'],
                    silent_source_correct=selected[f'silent_T{s}'][i]['correct'],silent_target_correct=selected[f'silent_T{t}'][i]['correct']))
    selected_ci=intervals(columns,n,a.bootstrap_repeats)
    for c in config.conditions():
        for e in c['exits']:
            v=repair_summary[c['id']][e];key=c['id']+'_'+e
            v.update(fixed_accuracy_ci=selected_ci[f'mean/{key}/correct'],genuine_repair_ci=selected_ci[f'repair/{key}'],harm_ci=selected_ci[f'harm/{key}'])
    summary=dict(status='PASS',rows=len(records),selected=n,exits=worker['exits'],selection_status=worker['selection_status'],
        scientific_status=('NO_ELIGIBLE_QUESTIONS' if not n else worker['scientific_status']) if checks['saved_top1_equal'] else 'REVIEW_REQUIRED',
        protocol=binding['protocol'],experiment_sha256=common.sha(binding),source_sha256=binding['source_sha256'],
        bootstrap=dict(repeats=a.bootstrap_repeats,seed=config.SEED,unit='question_paired',interval='pointwise95percent',simultaneous=False,selected_intervals_conditional_on_fixed_cohort=True),
        full_intervals=base_ci,selected_intervals=selected_ci,recovery=repair_summary,contrasts=contrasts,transitions=transitions,
        categories=category_summary,identity_diagnostics=checks,
        screening=dict(normal_T3_correct=sum(r['correct'] for r in full['normal_T3']),silent_T3_correct=sum(r['correct'] for r in full['silent_T3']),
            selected_fraction=n/len(records),nonpositive_selected_gold_probability_gap=sum(a['gold_probability']<=b['gold_probability'] for a,b in zip(selected['normal_T3'],selected['silent_T3'])),
            selected_probability_gap=distribution([a['gold_probability']-b['gold_probability'] for a,b in zip(selected['normal_T3'],selected['silent_T3'])])),
        label_mass={scope:{name:dict(distribution=distribution([v['label_mass'] for v in values]),fraction_below99=sum(v['label_mass']<.99 for v in values)/len(values) if values else None,
            fraction_below95=sum(v['label_mass']<.95 for v in values)/len(values) if values else None) for name,values in table.items()} for scope,table in (('full_baselines',full),('selected',selected))},
        limitations=['Selection uses T3 normal-correct/silent-wrong only; conclusions are conditional on this selected subset.',
            'Earlier-exit selected-cohort accuracy is not genuine repair rate; report same-exit silent-wrong denominators and harms.',
            'R1 occurs after L1..13; silent-conditioned text and trailing SEP remain at the moment of Audio50 replacement.',
            'All original gates remain active; the patched pass entry is also the gate residual previous.',
            'Tail-only control distinguishes recovery available without further core computation; text changes do not prove Options-only mediation.',
            'State sensitivity or distance toward normal does not establish improved reasoning.',
            'Late failure can reflect early text history, trailing SEP, mixed-state compatibility or remaining compute, not necessarily inability to reread.',
            'No probability-gap filter, epsilon ratio, clipping, full-option-text likelihood or free generation.'])
    write_csv(folder/'exit_metrics.csv',exits_csv);write_csv(folder/'paired_vs_silent.csv',paired_rows)
    write_csv(folder/'state_comparisons.csv',states_csv);write_csv(folder/'gate_observations.csv',gates_csv);write_csv(folder/'exit_transitions.csv',transition_rows)
    write_csv(folder/'recovery.csv',[dict(condition=c,exit=e,**{k:v for k,v in values.items() if not isinstance(v,dict)}) for c,exits in repair_summary.items() for e,values in exits.items()])
    write_csv(folder/'summary_metrics.csv',[dict(scope=scope,statistic=k,n=v['n'],mean=v['mean'],ci_low=v['ci95'][0] if v['ci95'] else None,ci_high=v['ci95'][1] if v['ci95'] else None)
        for scope,ci in (('full995',base_ci),('selected',selected_ci)) for k,v in ci.items()])
    try:
        from .plot import plot
        summary['plots']=plot(folder,summary)
    except ImportError as exc:summary.update(status='PASS_NUMERIC_PLOTS_UNAVAILABLE',plots=[],plot_error=repr(exc))
    common.write_json(folder/'summary.json',summary);return summary


def main(argv=None):
    from .storage import output_lock
    a=arguments.parse(argv)
    with output_lock(a.output_dir):s=analyze(a)
    print(json.dumps(dict(status=s['status'],rows=s['rows'],selected=s['selected'],exits=s['exits'],plots=s['plots'])),flush=True)
    return 0 if s['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
