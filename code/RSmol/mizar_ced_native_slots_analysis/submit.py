"""One vc job, one3090; all runs two isolated worker processes sequentially."""
from datetime import datetime
import hashlib
import json
import os
import shlex
import subprocess
from mizar_ced_loop_exit_analysis import storage
from . import config, worker


def command(args, tag):
    name = 'mizar-native-slots-'+args.target+'-'+hashlib.sha256(tag.encode()).hexdigest()[:12]
    compute = shlex.join(['bash', 'mizar_ced_native_slots_analysis/run.sh', 'evaluate',
                         *worker.forwarded(args, args.target)])
    return ['submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name,
        '-d', str(config.ROOT), 'JOB=1:1', str(config.ROOT/'log'/f'mizar-native-slots.{tag}.{args.target}.JOB.log'),
        '--cmd', compute]


def main(argv=None):
    args = worker.parser().parse_args(argv)
    names = config.TARGETS if args.target == 'all' else (args.target,)
    if args.check_args:
        print(json.dumps({'targets_sequential': names, 'vc_args': command(args, 'check_args'),
            'output': str(args.output_root), 'protocol': config.PROTOCOL}, default=str, ensure_ascii=False, indent=2))
        return 0
    for name in names:
        worker.preflight(worker.parser().parse_args(worker.forwarded(args, name)))
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    path = config.ROOT/'log'/f'mizar-native-slots.{tag}.submission.json'
    args_vc = command(args, tag)
    report = {'status': 'SUBMITTING', 'targets_sequential': names, 'vc_args': args_vc,
              'output_root': str(args.output_root)}
    storage.write_json(path, report)
    try:
        result = subprocess.run(['bash', '-lc', 'vc "$@"', 'mizar-native-slots', *args_vc],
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
