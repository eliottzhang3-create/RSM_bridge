"""Compute-node CPU recheck, a fresh GPU worker, then CPU-only calibration reports."""
import json
import os
import subprocess
import sys
import time
import traceback
from . import arguments, contract, inputs, io


def main(argv=None):
    launch = arguments.parse(argv, 'run')
    config = io.verify_seal(io.read(launch.config))
    a = arguments.from_config(config)
    report = dict(status='RUNNING', phase=1)
    owned = False
    try:
        from .admission import check, compare
        inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        try:
            ready, manifest = check(a)
        finally:
            if inherited is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = inherited
        compare(config['binding'], ready['binding'])
        if manifest != config['input_manifest']:
            raise ValueError('sampled inputs changed since submission')
        with io.lock(a.output_dir):
            io.claim(a.output_dir, config['binding'])
            owned = True
            path = a.output_dir / 'input_manifest.json'
            if path.exists() and io.read(path) != manifest:
                raise ValueError('existing frozen sample differs')
            io.write(path, manifest)
            io.write(a.output_dir / 'admission.json', ready)
            io.write(a.output_dir / 'experiment_report.json', report)
            if not (a.output_dir / 'raw_complete.json').exists():
                worker = [sys.executable, '-B', '-u', '-m',
                    'samsone356m_s2_option_logitnorm_calibration.worker', '--config', str(launch.config)]
                with (a.output_dir / 'worker.log').open('ab') as log:
                    done = subprocess.run(worker, stdout=log, stderr=subprocess.STDOUT, check=False)
                if done.returncode:
                    raise RuntimeError('GPU worker failed; inspect worker.log and worker_report.json')
            from .analyze import analyze
            summary = analyze(a.output_dir)
            inputs.verify_sources(manifest)
            if contract.source_identity() != config['binding']['source_sha256']:
                raise ValueError('source changed during calibration')
            report.update(status='PASS', samples=contract.SAMPLES, exits=3*contract.SAMPLES,
                stage='AWAITING_USER_RADIUS', radius_selected=False,
                scientific_status=summary['scientific_status'], report=str(a.output_dir/'analysis/radius_report.json'))
            io.write(a.output_dir / 'experiment_report.json', report)
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        path = a.output_dir/'experiment_report.json' if owned else a.output_dir.parent/(a.output_dir.name+f'.failure-{time.time_ns()}.json')
        io.write(path, report)
    print(json.dumps(report, allow_nan=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
