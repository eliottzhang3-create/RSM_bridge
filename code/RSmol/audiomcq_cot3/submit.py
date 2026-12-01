"""One single-GPU pilot submission, only after CPU source/environment checks."""
from datetime import datetime
import os
import shlex
import subprocess

from . import audit, common as c, environment


def command(args, tag):
    name = 'ac-cot3-pilot-' + c.digest([tag, str(args.output_dir)])[:12]
    forwarded = []
    for name_arg in ('data_dir', 'audit_dir', 'model_dir', 'tokenizer_dir', 'output_dir',
                     'max_input_tokens', 'max_new_tokens', 'max_attempts', 'seed'):
        forwarded.extend(['--' + name_arg.replace('_', '-'), str(getattr(args, name_arg))])
    compute = shlex.join(['bash', 'audiomcq_cot3/run.sh', 'pilot', *forwarded])
    return ['vc', 'submit', '-p', args.queue, '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name, '-d', str(c.ROOT),
            'JOB=1:1', str(c.ROOT / 'log/audiomcq_cot3' / (name + '.JOB.log')), '--cmd', compute]


def run(args):
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f') + f'_{os.getpid()}'
    cmd = command(args, tag)
    if args.check_args:
        return dict(status='PREVIEW', arguments=c.printable(args), command=cmd, samples=20)
    report = dict(status='FAILED', vc_attempted=False, command=cmd, samples=20)
    path = args.report or c.ROOT / 'log/audiomcq_cot3' / (tag + '.submission.json')
    if path.exists():
        raise FileExistsError(path)
    try:
        manifest, _ = audit.verify(args.audit_dir, args.data_dir)
        report['audit_sha256'] = manifest['sha256']
        report['environment'] = environment.check(args.model_dir, args.tokenizer_dir)
        if report['environment']['status'] != 'CPU_READY':
            raise RuntimeError('selected environment is incompatible; no GPU submitted; use env / clone_env.sh')
        report['selected_env'] = os.environ.get('CONDA_PREFIX')
        if not report['selected_env']:
            raise RuntimeError('activate the selected conda environment using run.sh')
        if args.preflight_only:
            report['status'] = 'CPU_READY'
        else:
            # Pass the exact environment path to compute, not just an unexported shell name.
            cmd[-1] = ' '.join(['env', shlex.quote('AUDIOMCQ_COT3_ENV=' + report['selected_env']), cmd[-1]])
            (c.ROOT / 'log/audiomcq_cot3').mkdir(parents=True, exist_ok=True)
            report['vc_attempted'] = True
            # Do not forward the login-node CPU check's empty visibility mask to vc.
            # The scheduler must supply its own single-GPU CUDA_VISIBLE_DEVICES.
            submission_env = dict(os.environ)
            submission_env.pop('CUDA_VISIBLE_DEVICES', None)
            done = subprocess.run(cmd, text=True, capture_output=True, check=False, env=submission_env)
            report.update(status='SUBMITTED' if done.returncode == 0 else 'FAILED',
                          returncode=done.returncode, stdout=done.stdout, stderr=done.stderr)
    except Exception as exc:
        report['error'] = repr(exc)
    c.write_json(path, report)
    return dict(report, submission_report=str(path))
