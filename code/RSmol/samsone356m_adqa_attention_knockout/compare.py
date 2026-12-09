"""Pair Original and FT by exact frozen inputs and plot one path with two model curves."""
import copy
import json
from samsone_stage1 import common
from . import config,arguments,results,inputs,metrics,storage


def compare(a):
    import numpy as np
    folders={m:a.output_root/m/a.intervention for m in config.MODELS}
    folders[a.model]=a.output_dir
    if any(not (p/'raw_complete.json').is_file() for p in folders.values()):
        return dict(status='PENDING_PEER',required=[str(p) for p in folders.values()])
    loaded={m:results.collect(p) for m,p in folders.items()}
    for model,(binding,_,_,_) in loaded.items():results.check_request(a,binding,model)
    left,right=(loaded[m] for m in config.MODELS)
    for field in ('manifest_sha256','intervention','protocol','workers','source_sha256','initial_checkpoint_sha256','tokenizer','text_config',
                  'whisper_config','feature_extractor_config','conditions','versions','torch_cuda_build'):
        if left[0][field]!=right[0][field]:raise ValueError('cross-model comparison differs: '+field)
    reports={};deltas={}
    for model,(binding,manifest,decisions,_) in loaded.items():
        reports[model],deltas[model]=results.statistics(manifest['records'],decisions,binding['conditions'],a.bootstrap_repeats)
    diff=deltas['full_s2']-deltas['original'];ci=metrics.bootstrap(diff,a.bootstrap_repeats)
    clusters=[r['audio']['path'] for r in left[1]['records']]
    cluster=metrics.bootstrap(diff,a.bootstrap_repeats,clusters=clusters) if len(set(clusters))<len(clusters) else None
    training=dict(conditions=[dict(path=c['path'],center=c['center'],start=c['start'],end=c['end'],
                                   mean_delta_pp=float(diff[:,j].mean()),ci_low=ci['low'][j],ci_high=ci['high'][j])
                              for j,c in enumerate(left[0]['conditions'][1:])],bootstrap=ci,cluster_bootstrap=cluster,
                  cluster_unit='dataset_relative_audio_path')
    destination=a.output_root/'comparison'/a.intervention/f'analysis_b{a.bootstrap_repeats}_seed1234'
    with storage.output_lock(destination):
        identity=dict(original_sha256=common.sha(left[0]),full_s2_sha256=common.sha(right[0]),repeats=a.bootstrap_repeats)
        storage.claim_output(destination,identity)
        report=dict(status='PASS_NUMERIC',models=reports,training_effect=training,input_audit=left[1]['audit'],
                    rows=len(left[1]['records']),identity=identity)
        common.write_json(destination/'comparison.json',report)
        np.savez_compressed(destination/'training_effect.npz',delta_pp=diff)
        from .plot import render
        report['plots']=render(destination,a.task,a.window_width,reports,training)
        report['status']='PASS' if report['plots']['status']=='PASS' else 'PASS_NUMERIC_PLOTS_UNAVAILABLE'
        common.write_json(destination/'comparison_report.json',report)
    return dict(status=report['status'],directory=str(destination),plots=report['plots'])


def main(argv=None):
    result=compare(arguments.parse(argv));print(json.dumps(result))
    return 0 if result['status']=='PASS' else 2 if result['status']=='PASS_NUMERIC_PLOTS_UNAVAILABLE' else 1


if __name__=='__main__':raise SystemExit(main())
