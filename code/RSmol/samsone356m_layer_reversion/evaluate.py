"""Allocated-node coordinator: independent four-card workers, complete merge, plots."""
import json
import os
import subprocess
import sys
import time
import traceback
from samsone_stage1 import common
from samsone_eval import storage
from . import arguments, config


def launch(a):
    return [sys.executable,'-u','-B','-m','torch.distributed.run','--standalone','--nnodes=1',
            '--nproc-per-node=4','--max-restarts=0','-m','samsone356m_layer_reversion.worker',*arguments.forwarded(a)]


def main(argv=None):
    a = arguments.parse(argv)
    if a.check_args:
        print(json.dumps(dict(arguments=common.printable(a),launch=launch(a),conditions=config.conditions(a.target))))
        return 0
    owned = False
    report = dict(status='RUNNING', target=a.target, expected_conditions=len(config.conditions(a.target)))
    try:
        # Prevent this CPU coordinator's environment checks from creating a GPU context.
        inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        try:
            from .admission import check
            ready, prepared = check(a)
        finally:
            if inherited is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES',None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = inherited
        binding = ready['binding']
        with storage.output_lock(a.output_dir):
            storage.claim_output(a.output_dir, binding)
            owned = True
            report['experiment_sha256'] = common.sha(binding)
            path = a.output_dir/'input_catalog.json'
            if path.exists() and json.loads(path.read_text(encoding='utf-8')) != prepared[2]:
                raise ValueError('saved catalog differs')
            common.write_json(path, prepared[2])
            path = a.output_dir/'official_scorer.py'
            if path.exists() and common.file_sha(path) != binding['scorer_sha256']:
                raise ValueError('saved official scorer differs')
            path.write_bytes(a.evaluation_script.read_bytes())
            common.write_json(a.output_dir/'admission.json', ready)
            common.write_json(a.output_dir/'experiment_report.json', report)
            with (a.output_dir/'torchrun.log').open('ab') as log:
                log.write(b'\nAllocated four-GPU layer restoration invocation\n')
                log.flush()
                completed = subprocess.run(launch(a),stdout=log,stderr=subprocess.STDOUT,check=False,
                                           env={**os.environ,'OMP_NUM_THREADS':'1'})
            if completed.returncode:
                raise RuntimeError(f'torchrun exited {completed.returncode}; see torchrun.log and ranks/rankXX/worker_report.json')
            from .analyze import analyze
            analysis = analyze(a.output_dir)
            report.update(status=analysis['status'], analysis_report=str(a.output_dir/'analysis/analysis_report.json'),
                          completed_conditions=len(analysis['conditions']), plots=analysis['plots'])
            common.write_json(a.output_dir/'experiment_report.json', report)
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        path = a.output_dir/'experiment_report.json' if owned else a.output_dir.parent/(a.output_dir.name+f'.failure-{time.time_ns()}.json')
        common.write_json(path,report)
    print(json.dumps(dict(report,output_dir=str(a.output_dir)),ensure_ascii=False))
    return 0 if report['status']=='PASS' else 2 if report['status']=='PASS_NUMERIC_PLOTS_UNAVAILABLE' else 1


if __name__ == '__main__':
    raise SystemExit(main())
