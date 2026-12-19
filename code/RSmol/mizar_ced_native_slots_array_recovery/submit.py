"""Standard-library login entry: one3090 job for exact MeSH array recovery."""
from datetime import datetime
import hashlib
import json
import os
import shlex
import subprocess

from mizar_ced_loop_exit_analysis import storage
from mizar_ced_native_slots_analysis import config, worker
from . import recover


def command(args, tag):
    compute = shlex.join(['bash', 'mizar_ced_native_slots_array_recovery/run.sh',
                         *worker.forwarded(args, 'mesh')])
    return ['submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c', '8', '-m', '32G', '-g', '1', '-n', '1',
        '-j', 'mizar-mesh-arrays-recover-'+hashlib.sha256(tag.encode()).hexdigest()[:12],
        '-d', str(config.ROOT), 'JOB=1:1', str(config.ROOT/'log'/f'mizar-mesh-arrays-recover.{tag}.JOB.log'),
        '--cmd', compute]


def main(argv=None):
    args = recover.parser().parse_args(argv)
    recover.locations(args)
    if args.check_args:
        print(json.dumps({'target': 'mesh', 'vc_args': command(args, 'check_args'),
            'output': str(args.output_root), 'recovery_root': str(recover.locations(args)[2])}, indent=2))
        return 0
    recover.preflight(args)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    path = config.ROOT/'log'/f'mizar-mesh-arrays-recover.{tag}.submission.json'
    args_vc = command(args, tag)
    report = {'status': 'SUBMITTING', 'target': 'mesh', 'vc_args': args_vc,
              'output_root': str(args.output_root), 'recovery_root': str(recover.locations(args)[2])}
    storage.write_json(path, report)
    try:
        result = subprocess.run(['bash', '-lc', 'vc "$@"', 'mizar-mesh-array-recovery', *args_vc],
            cwd=config.ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
        report.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                      status='SUBMITTED' if result.returncode == 0 else 'FAILED')
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc))
    storage.write_json(path, report)
    print(json.dumps({**report, 'submission_report': str(path)}, ensure_ascii=False), flush=True)
    return 0 if report['status'] == 'SUBMITTED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
