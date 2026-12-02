"""CPU preparation before exactly one 4x4090 vc submission."""
from __future__ import annotations

from datetime import datetime, timezone
import os
import shlex
import subprocess

from audiomcq_cot3 import common as b
from . import common as c, merge, prepare


def command(args, tag):
    name = 'ac-cot3-4x4090-' + b.digest([tag, str(args.run_dir)])[:12]
    compute = shlex.join(['bash', 'audiomcq_cot3_full_4x4090/run.sh', 'launch', '--run-dir', str(args.run_dir),
                          '--startup-timeout', str(args.startup_timeout)])
    return ['vc', 'submit', '-p', 'pdgpu-4090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '32', '-m', '128G', '-g', '4', '-n', '1', '-j', name, '-d', str(c.ROOT),
            'JOB=1:1', str(c.ROOT / 'log/audiomcq_cot3_full_4x4090' / (name + '.JOB.log')), '--cmd', compute]


def run(args):
    tag = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    cmd = command(args, tag)
    if args.check_args:
        return dict(status='PREVIEW', command=cmd, arguments=b.printable(args), world_size=c.WORLD)
    path = args.report or c.ROOT / 'log/audiomcq_cot3_full_4x4090' / (tag + '.submission.json')
    if path.exists():
        raise FileExistsError(path)
    result = dict(status='FAILED', run_dir=str(args.run_dir), vc_attempted=False, command=cmd)
    try:
        result['preparation'] = prepare.run(args)
        prefix = os.environ.get('CONDA_PREFIX')
        if not prefix:
            raise RuntimeError('use the conda-activating full run.sh entrypoint')
        result['selected_environment'] = prefix
        if (args.run_dir / 'manifest.seal.json').exists():
            result.update(merge.verify(args.run_dir))
        elif args.preflight_only:
            result['status'] = 'PREPARED'
        else:
            cmd[-1] = 'env ' + shlex.quote('AUDIOMCQ_COT3_ENV=' + prefix) + ' ' + cmd[-1]
            (c.ROOT / 'log/audiomcq_cot3_full_4x4090').mkdir(parents=True, exist_ok=True)
            env = dict(os.environ)
            env.pop('CUDA_VISIBLE_DEVICES', None)
            result['vc_attempted'] = True
            done = subprocess.run(cmd, text=True, capture_output=True, check=False, env=env)
            result.update(status='SUBMITTED' if done.returncode == 0 else 'FAILED',
                          returncode=done.returncode, stdout=done.stdout, stderr=done.stderr)
    except Exception as exc:
        result['error'] = repr(exc)
    b.write_json(path, result)
    return dict(result, submission_report=str(path))
