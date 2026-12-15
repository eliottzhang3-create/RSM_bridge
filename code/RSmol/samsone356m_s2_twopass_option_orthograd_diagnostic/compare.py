"""Compare the new two-exit run with existing completed three-model diagnostics."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

from .protocol import UPDATES, INTERVAL, SOURCE_STEP

EXITS={'full32':1,'loop_ce':3,'loop_logitnorm':3,'loop_orthograd':2}
SOURCE_RUNS={'full32':('samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1','formal_20261203_171653358432114'),
    'loop_ce':('samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1','formal_20261204_162009193873395'),
    'loop_logitnorm':('samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1','formal_20261212_151349137648162'),
    'loop_orthograd':('samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1','formal_20261214_132552594086383')}


def read_run(path,key):
    root=Path(path)
    if (root/'formal').is_dir():root/='formal'
    report=json.loads((root/'training_report.json').read_text(encoding='utf8'))
    if (report.get('status')!='PASS' or report.get('experiment')!=key
            or report.get('optimizer_steps')!=UPDATES or report.get('source_step')!=SOURCE_STEP
            or report.get('checkpoint_saved') is not False
            or report.get('diagnostic_records')!=UPDATES//INTERVAL):
        raise ValueError('incomplete or wrong diagnostic run: '+str(root))
    source=report.get('source',{})
    route,run=SOURCE_RUNS[key]
    expected_suffix='/'+route+'/'+run+'/formal/checkpoints/model--step-12789.ckpt'
    if (source.get('source_step')!=SOURCE_STEP or source.get('source_route')!=route
            or not source.get('identity',{}).get('path','').endswith(expected_suffix)
            or source.get('optimizer_restored') is not False
            or source.get('scheduler_restored') is not False or source.get('rng_restored') is not False):
        raise ValueError('wrong source checkpoint or initialization policy: '+str(root))
    rows=[json.loads(line) for line in (root/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
    if [r['step'] for r in rows]!=list(range(INTERVAL,UPDATES+1,INTERVAL)):
        raise ValueError('missing or duplicated diagnostic steps: '+str(root))
    want_exits={f'T{i+1}' for i in range(EXITS[key])}
    want_pairs={f'T{i+1}->T{j+1}' for i in range(EXITS[key]) for j in range(i+1,EXITS[key])}
    for row in rows:
        d=row.get('option_diagnostic',{})
        if (row.get('experiment')!=key or row.get('source_step')!=SOURCE_STEP
                or row.get('metric_timing')!='train_forward_before_optimizer_update'
                or d.get('actual_samples',0)<=0 or set(d.get('raw_metrics_by_exit',{}))!=want_exits
                or set(d.get('transitions',{}))!=want_pairs):
            raise ValueError('wrong diagnostic schema or metric timing: '+str(root))
    return report,rows


def flatten(value,prefix=''):
    result={}
    for key,item in value.items():
        name=prefix+key
        if isinstance(item,dict):result.update(flatten(item,name+'.'))
        else:result[name]=item
    return result


def aggregate(rows):
    n=sum(r['option_diagnostic']['actual_samples'] for r in rows)
    first=rows[0]['option_diagnostic']
    result=dict(sampled_updates=len(rows),sampled_examples=n,by_exit={},ratios={},transitions={})
    for t,metrics in first['raw_metrics_by_exit'].items():
        result['by_exit'][t]={metric:sum(r['option_diagnostic']['raw_metrics_by_exit'][t][metric]
            *r['option_diagnostic']['actual_samples'] for r in rows)/n for metric in metrics}
    for pair in first['raw_norm_ratio_mean']:
        count=sum(r['option_diagnostic']['raw_norm_ratio_valid_samples'][pair] for r in rows)
        numerator=sum((r['option_diagnostic']['raw_norm_ratio_mean'][pair] or 0)
            *r['option_diagnostic']['raw_norm_ratio_valid_samples'][pair] for r in rows)
        result['ratios'][pair]=dict(mean=numerator/count if count else None,valid_samples=count)
    for pair in first['transitions']:
        records=[(r['option_diagnostic']['transitions'][pair],r['option_diagnostic']['actual_samples']) for r in rows]
        value={metric:sum(v[metric]*count for v,count in records)/n
            for metric in ('wrong_to_right_fraction','right_to_wrong_fraction','net_correction_fraction','unchanged_prediction_fraction')}
        wrong_n=sum(v['unchanged_wrong_samples'] for v,count in records)
        numerator=sum((v['unchanged_wrong_confidence_delta_mean'] or 0)*v['unchanged_wrong_samples'] for v,count in records)
        value.update(unchanged_wrong_samples=wrong_n,unchanged_wrong_confidence_delta_mean=numerator/wrong_n if wrong_n else None)
        for metric in ('wrong_to_right','right_to_wrong'):
            value[metric+'_count']=sum(round(v[metric+'_fraction']*count) for v,count in records)
        result['transitions'][pair]=value
    return result


def compare(runs):
    reference_report,reference=runs['full32']
    for key,(report,rows) in runs.items():
        if (report['source']['dataset_seal']!=reference_report['source']['dataset_seal']
                or report['geometry']!=reference_report['geometry']
                or report['rank_coverage']!=reference_report['rank_coverage']
                or report['consumed_samples']!=reference_report['consumed_samples']
                or report['lr_horizon_steps']!=reference_report['lr_horizon_steps']):
            raise ValueError('training data/geometry/coverage differs: '+key)
        for a,b in zip(reference,rows):
            if (a['current_batch_sha256']!=b['current_batch_sha256']
                    or a['option_diagnostic']['actual_samples']!=b['option_diagnostic']['actual_samples']
                    or not math.isclose(a['lr_used'],b['lr_used'],rel_tol=1e-14,abs_tol=0)):
                raise ValueError('current-step batch or main LR differs: '+key+' step'+str(a['step']))
    return {key:dict(experiment=key,final_exit=f'T{EXITS[key]}',all=aggregate(rows),
        early=aggregate(rows[:10]),late=aggregate(rows[-10:]),
        quarters=[aggregate(rows[i:i+10]) for i in range(0,len(rows),10)])
        for key,(_,rows) in runs.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--previous-root',type=Path,help='existing parent directory containing full32/loop_ce/loop_logitnorm')
    for key in EXITS:p.add_argument('--'+key.replace('_','-'),type=Path,required=key=='loop_orthograd')
    p.add_argument('--csv',action='store_true',help='print40x4 flattened records to stdout')
    args=p.parse_args()
    paths={}
    for key in EXITS:
        path=getattr(args,key)
        if path is None and args.previous_root is not None and key!='loop_orthograd':path=args.previous_root/key
        if path is None:p.error('provide --previous-root or all three previous-run paths')
        paths[key]=path
    runs={key:read_run(path,key) for key,path in paths.items()}
    summary=compare(runs)
    if args.csv:
        flat=[dict(experiment=key,step=row['step'],final_exit=f'T{EXITS[key]}',loss=row['loss'],
            **flatten(row['option_diagnostic'])) for key,(_,rows) in runs.items() for row in rows]
        fields=list(dict.fromkeys(k for row in flat for k in row))
        writer=csv.DictWriter(sys.stdout,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(flat)
    else:
        for value in summary.values():print(json.dumps(value,ensure_ascii=False))


if __name__=='__main__':main()
