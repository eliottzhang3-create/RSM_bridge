"""CPU-only numeric analysis; raw/model/audio assets are never modified."""
import json
from samsone_stage1 import common
from . import arguments,results,inputs,config


def analyze(a):
    binding,manifest,decisions,uuids=results.collect(a.output_dir)
    results.check_request(a,binding)
    summary,delta=results.statistics(manifest['records'],decisions,binding['conditions'],a.bootstrap_repeats)
    diagnostics=[]
    for rank in range(config.WORLD):
        control=inputs.read(a.output_dir/'ranks'/f'rank{rank:02d}'/'controls.json')
        for name,v in control.get('diagnostics',{}).items():
            if not v.get('finite',True) or not v.get('full_top1_equal',True) or not v.get('label_top1_equal',True):
                diagnostics.append(dict(rank=rank,control=name,**v))
    summary.update(model=binding['model'],task=binding['task'],protocol=binding['protocol'],gpu_uuids=uuids,
                   scientific_status='REVIEW_REQUIRED' if diagnostics else 'READY_FOR_INTERPRETATION',diagnostic_disagreements=diagnostics,
                   experiment_sha256=common.sha(binding),input_audit=manifest['audit'],status='PASS_NUMERIC')
    destination=results.write(a.output_dir,binding,manifest,decisions,summary,delta,a.bootstrap_repeats)
    from .plot import render
    plots=render(destination,summary)
    summary.update(status='PASS' if plots['status']=='PASS' else 'PASS_NUMERIC_PLOTS_UNAVAILABLE',plots=plots)
    common.write_json(destination/'analysis_report.json',summary)
    return summary


def main(argv=None):
    a=arguments.parse(argv);report=analyze(a)
    print(json.dumps(dict(status=report['status'],plots=report['plots'])))
    return 0 if report['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
