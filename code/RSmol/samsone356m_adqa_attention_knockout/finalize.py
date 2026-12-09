"""Once all eight jobs finish, render four paired figures on shared y limits."""
import copy
import json
from samsone_stage1 import common
from . import config,arguments,results,metrics,plot,storage


def finalize(a):
    targets={(m,p):a.output_root/m/p for m in config.MODELS for p in config.PATHS}
    pending=[str(d) for d in targets.values() if not (d/'raw_complete.json').is_file()]
    if pending:return dict(status='PENDING_EXPERIMENTS',required=pending)
    loaded={k:results.collect(d) for k,d in targets.items()}
    first=next(iter(loaded.values()))[0]
    reports={};identities={};effects={};model_states={}
    for (model,path),(binding,manifest,decisions,_) in loaded.items():
        request=copy.copy(a);request.model=model;request.intervention=path
        results.check_request(request,binding)
        state=(binding['checkpoint_sha256'],binding['state_sha256'])
        if model in model_states and model_states[model]!=state:
            raise ValueError('four-figure model checkpoint/state differs between paths: '+model)
        model_states[model]=state
        for field in ('manifest_sha256','protocol','source_sha256','initial_checkpoint_sha256','tokenizer',
                      'text_config','whisper_config','feature_extractor_config','versions','torch_cuda_build'):
            if binding[field]!=first[field]:raise ValueError('four-figure pairing differs: '+field)
        report,delta=results.statistics(manifest['records'],decisions,binding['conditions'],a.bootstrap_repeats)
        reports.setdefault(path,{})[model]=report
        effects[(model,path)]=delta
        identities[model+'/'+path]=common.sha(binding)
    ylim=plot.limits({m+'/'+p:s for p,models in reports.items() for m,s in models.items()})
    destination=a.output_root/'comparison'/f'analysis_b{a.bootstrap_repeats}_seed1234'
    with storage.output_lock(destination):
        storage.claim_output(destination,dict(identities=identities,repeats=a.bootstrap_repeats))
        figures=[];training={}
        for path in config.PATHS:
            result=plot.render(destination,'adqa',a.window_width,reports[path],ylim=ylim);figures.append(result)
            diff=effects[('full_s2',path)]-effects[('original',path)]
            clusters=[r['audio']['path'] for r in manifest['records']]
            training[path]=dict(mean_delta_pp=diff.mean(0).tolist(),bootstrap=metrics.bootstrap(diff,a.bootstrap_repeats),
                cluster_bootstrap=metrics.bootstrap(diff,a.bootstrap_repeats,clusters=clusters) if len(set(clusters))<len(clusters) else None)
        status='PASS' if all(f['status']=='PASS' for f in figures) else 'PASS_NUMERIC_PLOTS_UNAVAILABLE'
        report=dict(status=status,figures=figures,shared_ylim=ylim,identities=identities,models=reports,
                    training_effect=training,rows=first['rows'],repeats=a.bootstrap_repeats)
        common.write_json(destination/'four_experiments_report.json',report)
    return dict(status=status,directory=str(destination),files=[f for r in figures for f in r.get('files',[])])


def main(argv=None):
    result=finalize(arguments.parse(argv));print(json.dumps(result));return int(result['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
