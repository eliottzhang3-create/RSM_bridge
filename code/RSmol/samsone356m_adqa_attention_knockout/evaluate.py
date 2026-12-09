"""Allocated node coordinator; one independent worker then verified CPU analysis."""
import json
import os
import subprocess
import sys
import time
import traceback
from samsone_stage1 import common
from . import config,arguments,inputs,storage


def launch(a):
    return [sys.executable,'-u','-B','-m','samsone356m_adqa_attention_knockout.worker',*arguments.forwarded(a)]


def main(argv=None):
    a=arguments.parse(argv);owned=False;report=dict(status='RUNNING',model=a.model,task=a.task,intervention=a.intervention)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),launch=launch(a))));return 0
    try:
        inherited=os.environ.get('CUDA_VISIBLE_DEVICES');os.environ['CUDA_VISIBLE_DEVICES']=''
        try:
            from .admission import check
            ready,manifest=check(a)
        finally:
            if inherited is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else:os.environ['CUDA_VISIBLE_DEVICES']=inherited
        if ready['status']!='READY_FOR_GPU':raise ValueError('CPU admission not ready')
        binding=ready['binding']
        with storage.output_lock(a.output_dir):
            storage.claim_output(a.output_dir,binding);owned=True
            report.update(experiment_sha256=common.sha(binding),input_audit=manifest.get('audit'))
            common.write_json(a.output_dir/'input_manifest.json',manifest)
            common.write_json(a.output_dir/'admission.json',ready)
            common.write_json(a.output_dir/'experiment_report.json',report)
            if not (a.output_dir/'raw_complete.json').exists():
                with (a.output_dir/'worker.log').open('ab') as log:
                    completed=subprocess.run(launch(a),stdout=log,stderr=subprocess.STDOUT,check=False,
                                             env={**os.environ,'OMP_NUM_THREADS':'1'})
                if completed.returncode:raise RuntimeError(f'single-GPU worker exited {completed.returncode}; inspect worker.log and ranks/rank00/worker_report.json')
            from . import results
            _,_,_,uuids=results.collect(a.output_dir)
            common.write_json(a.output_dir/'raw_complete.json',dict(status='PASS',experiment_sha256=common.sha(binding),
                              rows=len(manifest['records']),conditions=len(binding['conditions']),gpu_uuids=uuids))
            from .analyze import analyze
            summary=analyze(a)
            report.update(status=summary['status'],rows=len(manifest['records']),conditions=len(binding['conditions']),plots=summary['plots'])
            common.write_json(a.output_dir/'experiment_report.json',report)
        from .compare import compare
        try:report['comparison']=compare(a)
        except RuntimeError as exc:
            if 'output in use:' not in str(exc):raise
            report['comparison']=dict(status='PEER_COMPARISON_IN_PROGRESS')
        from .finalize import finalize
        try:report['four_figures']=finalize(a)
        except RuntimeError as exc:
            if 'output in use:' not in str(exc):raise
            report['four_figures']=dict(status='FOUR_FIGURES_IN_PROGRESS')
        if any(report.get(key,{}).get('status')=='PASS_NUMERIC_PLOTS_UNAVAILABLE' for key in ('comparison','four_figures')):
            report['status']='PASS_NUMERIC_PLOTS_UNAVAILABLE'
        common.write_json(a.output_dir/'experiment_report.json',report)
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        if hasattr(exc,'gold_audit'):report['gold_audit']=exc.gold_audit
        if hasattr(exc,'input_mismatch'):report['input_mismatch']=exc.input_mismatch
        path=a.output_dir/'experiment_report.json' if owned else a.output_dir.parent/(a.output_dir.name+f'.failure-{time.time_ns()}.json')
        common.write_json(path,report)
    print(json.dumps(dict(report,output_dir=str(a.output_dir))))
    return 0 if report['status']=='PASS' else 2 if report['status']=='PASS_NUMERIC_PLOTS_UNAVAILABLE' else 1


if __name__=='__main__':raise SystemExit(main())
