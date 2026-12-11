"""Allocated single-card coordinator, frozen screening cohort and automatic CPU analysis."""
import json
import os
import subprocess
import sys
import time
import traceback
from samsone_stage1 import common
from . import arguments,inputs,storage


def launch(a):return [sys.executable,'-u','-B','-m','samsone356m_mmar_silence_restore.worker',*arguments.forwarded(a)]


def main(argv=None):
    a=arguments.parse(argv);owned=False;report=dict(status='RUNNING',task='mmar',workers=1)
    if a.check_args:print(json.dumps(dict(arguments=common.printable(a),launch=launch(a))));return 0
    try:
        inherited=os.environ.get('CUDA_VISIBLE_DEVICES');os.environ['CUDA_VISIBLE_DEVICES']=''
        try:
            from .admission import check
            ready,manifest=check(a)
        finally:
            if inherited is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else:os.environ['CUDA_VISIBLE_DEVICES']=inherited
        if ready['status']!='READY_FOR_GPU':raise ValueError('CPU admission failed')
        binding=ready['binding']
        with storage.output_lock(a.output_dir):
            storage.claim_output(a.output_dir,binding);owned=True
            common.write_json(a.output_dir/'admission.json',ready);common.write_json(a.output_dir/'input_manifest.json',manifest)
            report['experiment_sha256']=common.sha(binding);common.write_json(a.output_dir/'experiment_report.json',report)
            if not (a.output_dir/'raw_complete.json').exists():
                with (a.output_dir/'worker.log').open('ab') as log:
                    done=subprocess.run(launch(a),stdout=log,stderr=subprocess.STDOUT,check=False,env={**os.environ,'OMP_NUM_THREADS':'1'})
                if done.returncode:raise RuntimeError('worker failed; inspect worker.log and worker/worker_report.json')
            from . import results
            _,_,_,worker=results.collect(a.output_dir)
            common.write_json(a.output_dir/'raw_complete.json',dict(status='PASS',experiment_sha256=common.sha(binding),
                rows=worker['rows'],selected=worker['selected'],exits=worker['exits'],artifact_inventory_sha256=worker['artifact_inventory_sha256']))
            from .analyze import analyze
            summary=analyze(a)
            report.update(status=summary['status'],rows=summary['rows'],selected=summary['selected'],exits=summary['exits'],
                selection_status=summary['selection_status'],scientific_status=summary['scientific_status'],plots=summary['plots'])
            common.write_json(a.output_dir/'experiment_report.json',report)
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        path=a.output_dir/'experiment_report.json' if owned else a.output_dir.parent/(a.output_dir.name+f'.failure-{time.time_ns()}.json')
        common.write_json(path,report)
    print(json.dumps(dict(report,output_dir=str(a.output_dir))),flush=True)
    return 0 if report['status']=='PASS' else 2 if report['status']=='PASS_NUMERIC_PLOTS_UNAVAILABLE' else 1


if __name__=='__main__':raise SystemExit(main())
