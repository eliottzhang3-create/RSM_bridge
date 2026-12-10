"""CPU-only numeric analysis; raw/model/audio assets are never modified."""
import json
from samsone_stage1 import common
from . import arguments,results,inputs


def analyze(a):
    binding,manifest,decisions,uuids=results.collect(a.output_dir)
    results.check_request(a,binding)
    summary,delta=results.statistics(manifest['records'],decisions,binding['conditions'],a.bootstrap_repeats)
    summary.update(model=binding['model'],task=binding['task'],protocol=binding['protocol'],gpu_uuids=uuids,
                   experiment_sha256=common.sha(binding),input_audit=manifest['audit'],status='PASS_NUMERIC',
                   scientific_status='DESCRIPTIVE_PAIRED_INTERVENTION_RESULTS',
                   score_scope='restricted first-label readout, not official free-generation MMAR accuracy',
                   numeric_controls=inputs.read(a.output_dir/'ranks/rank00/controls.json'))
    destination=results.write(a.output_dir,binding,manifest,decisions,summary,delta,a.bootstrap_repeats)
    from .plot import render
    plots=render(destination,a.task,a.window_width,{a.model:summary})
    summary.update(status='PASS' if plots['status']=='PASS' else 'PASS_NUMERIC_PLOTS_UNAVAILABLE',plots=plots)
    common.write_json(destination/'analysis_report.json',summary)
    return summary


def main(argv=None):
    a=arguments.parse(argv);report=analyze(a)
    print(json.dumps(dict(status=report['status'],plots=report['plots'])))
    return 0 if report['status']=='PASS' else 2


if __name__=='__main__':raise SystemExit(main())
