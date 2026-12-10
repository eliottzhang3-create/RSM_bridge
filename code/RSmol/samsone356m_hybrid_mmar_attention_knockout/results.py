"""Read-only rank verification, per-question paired statistics and numeric artifacts."""
import csv
import json
from pathlib import Path
from samsone_stage1 import common
from . import config,inputs,storage,metrics


def collect(directory):
    directory=Path(directory);binding=inputs.read(directory/'run_config.json')
    manifest=inputs.verify(inputs.read(directory/'input_manifest.json'))
    conditions=config.conditions(binding['protocol']['width'],binding['protocol']['path']);records=manifest['records']
    if (binding['protocol']!=config.protocol(binding['protocol']['width'],binding['protocol']['path']) or binding['conditions']!=conditions or
            binding.get('workers')!=config.WORLD or binding['rows']!=len(records) or binding['manifest_sha256']!=manifest['manifest_sha256']):
        raise ValueError('root input/protocol/condition identity differs')
    decisions=[[None]*len(conditions) for _ in records];uuids=[]
    for rank in range(config.WORLD):
        folder=directory/'ranks'/f'rank{rank:02d}';report=inputs.read(folder/'worker_report.json')
        controls=inputs.read(folder/'controls.json')
        if (report.get('status')!='PASS' or report.get('rank')!=rank or not report.get('state_unchanged') or
                report.get('experiment_sha256')!=common.sha(binding) or report.get('indices')!=list(range(rank,len(records),config.WORLD)) or
                controls.get('status')!='PASS' or controls.get('experiment_sha256')!=common.sha(binding) or
                report.get('controls_sha256')!=common.file_sha(folder/'controls.json') or
                report.get('raw_sha256')!=common.file_sha(folder/'samples.jsonl')):
            raise ValueError('worker/control/raw coverage or identity differs: '+str(rank))
        uuid=report.get('gpu_uuid')
        if not isinstance(uuid,str) or not uuid or uuid in uuids:raise ValueError(f'{config.WORLD} distinct GPU UUIDs required')
        uuids.append(uuid)
        rows=storage.read_complete(folder/'samples.jsonl',records,conditions,rank)
        if len(rows)!=report['rows']:raise ValueError('worker row count differs')
        for row in rows:decisions[row['index']][row['sequence']%len(conditions)]=row['decision']
    if any(d is None for row in decisions for d in row):raise ValueError('missing sample/condition result')
    marker=directory/'raw_complete.json'
    if marker.exists():
        complete=inputs.read(marker)
        if complete!=dict(status='PASS',experiment_sha256=common.sha(binding),rows=len(records),
                          conditions=len(conditions),gpu_uuids=uuids):
            raise ValueError('raw completion marker identity/coverage differs')
    return binding,manifest,decisions,uuids


def check_request(a,binding,model=None):
    if (binding['task']!=a.task or binding['model']!=(model or a.model) or
            binding['protocol']!=config.protocol(a.window_width,a.path)):
        raise ValueError('analysis request differs from frozen model/task/protocol')


def statistics(records,decisions,conditions,repeats,seed=1234):
    import numpy as np
    probabilities=np.asarray([[d['gold_probability'] for d in row] for row in decisions],dtype=np.float64)
    correct=np.asarray([[d['correct'] for d in row] for row in decisions],dtype=bool)
    delta=100*(probabilities[:,1:]-probabilities[:,:1])
    ci=metrics.bootstrap(delta,repeats,seed)
    accuracy_delta=100*(correct[:,1:].astype(float)-correct[:,:1].astype(float))
    accuracy_ci=metrics.bootstrap(accuracy_delta,repeats,seed)
    clusters=[r['audio']['path'] for r in records]
    clustered=metrics.bootstrap(delta,repeats,seed,clusters) if len(set(clusters))<len(clusters) else None
    result=[]
    for j,condition in enumerate(conditions[1:],1):
        groups={}
        for name in dict.fromkeys(r['group'] for r in records):
            mask=np.asarray([r['group']==name for r in records])
            groups[name]=dict(rows=int(mask.sum()),mean_delta_pp=float(delta[mask,j-1].mean()),
                              accuracy_percent=float(100*correct[mask,j].mean()))
        result.append(dict(**condition,actual_width=len(condition['layers']),rows=len(records),
                           effective_attention_calls=config.expected_mask_audit(records[0],condition)['effective_attention_calls'],
                           zero_target_calls=[{k:c[k] for k in ('logical','physical','outer','repeat','bank')}
                               for c in config.expected_mask_audit(records[0],condition)['zero_target_calls']],
                           mean_delta_pp=float(delta[:,j-1].mean()),ci_low=ci['low'][j-1],ci_high=ci['high'][j-1],
                           accuracy_percent=float(100*correct[:,j].mean()),
                           accuracy_change_pp=float(100*(correct[:,j].mean()-correct[:,0].mean())),
                           accuracy_ci_low=accuracy_ci['low'][j-1],accuracy_ci_high=accuracy_ci['high'][j-1],
                           mean_gold_margin=float(np.mean([row[j]['gold_margin'] for row in decisions])),
                           mean_gold_nll=float(np.mean([row[j]['gold_nll'] for row in decisions])),
                           mean_option_entropy=float(np.mean([row[j]['option_entropy_normalized'] for row in decisions])),
                           baseline_outcome_groups={name:dict(rows=int(mask.sum()),
                               accuracy_change_pp=float(accuracy_delta[mask,j-1].mean()) if mask.any() else None,
                               gold_probability_change_pp=float(delta[mask,j-1].mean()) if mask.any() else None)
                               for name,mask in (('baseline_correct',correct[:,0]),('baseline_wrong',~correct[:,0]))},
                           correct_to_wrong=int((correct[:,0]&~correct[:,j]).sum()),
                           wrong_to_correct=int((~correct[:,0]&correct[:,j]).sum()),groups=groups))
    baseline=dict(rows=len(records),accuracy_percent=float(100*correct[:,0].mean()),
                  mean_gold_probability=float(probabilities[:,0].mean()),
                  mean_label_mass=float(np.mean([r[0]['label_mass'] for r in decisions])),
                  label_mass_quantiles=np.quantile([r[0]['label_mass'] for r in decisions],[0,.05,.5,.95,1]).tolist())
    return dict(baseline=baseline,conditions=result,bootstrap=ci,cluster_bootstrap=clustered,
                accuracy_bootstrap=accuracy_ci,stages=config.protocol()['stages'],reentry_after_logical=28,recombine_after_logical=39,
                cluster_unit='canonical_audio_path',accuracy_cluster_bootstrap=metrics.bootstrap(accuracy_delta,repeats,seed,clusters) if clustered else None),delta


def write(directory,binding,manifest,decisions,summary,delta,repeats):
    import numpy as np
    destination=Path(directory)/f'analysis_b{repeats}_seed1234'
    with storage.output_lock(destination):
        storage.claim_output(destination,dict(experiment_sha256=common.sha(binding),analysis_version=1,repeats=repeats))
        common.write_json(destination/'summary.json',summary)
        with (destination/'window_metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            columns=('id','path','center','start','end','actual_width','rows','mean_delta_pp','ci_low','ci_high',
                     'accuracy_percent','accuracy_change_pp','accuracy_ci_low','accuracy_ci_high','correct_to_wrong','wrong_to_correct',
                     'mean_gold_margin','mean_gold_nll','mean_option_entropy','selected_attention_calls','doubled_logical_layers',
                     'effective_attention_calls','zero_target_calls','crossed_stage_boundaries','crosses_reentry','crosses_recombine','coordinates')
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for r in summary['conditions']:
                writer.writerow({k:json.dumps(r[k],ensure_ascii=False) if isinstance(r[k],(list,dict)) else r[k] for k in columns})
        np.savez_compressed(destination/'paired_deltas.npz',delta_pp=delta)
        with (destination/'window_ranges.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            columns=('id','path','center','start','end','logical','physical','outer','stage','attention_passes','inner_prefix')
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for c in binding['conditions'][1:]:
                for position in c['coordinates']:
                    writer.writerow({k:position[k] if k in position else c[k] for k in columns})
        common.write_json(destination/'row_map.json',[dict(index=r['index'],id=r['id'],group=r['group'],
                                                          audio_path=r['audio']['path']) for r in manifest['records']])
        with (destination/'paired_probabilities.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
            for record,values in zip(manifest['records'],decisions):
                for condition,value in zip(binding['conditions'],values):
                    stream.write(json.dumps(dict(index=record['index'],id=record['id'],condition=condition['id'],
                                                 decision=value),allow_nan=False)+'\n')
    return destination
