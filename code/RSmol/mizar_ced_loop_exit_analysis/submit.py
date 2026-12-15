"""Three independent single-GPU jobs on pdgpu-3090; no model loading on login."""
import argparse
from datetime import datetime
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

from . import config, storage, worker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', nargs='?', choices=('all', *config.TARGETS), default='all')
    parser.add_argument('--check-args', action='store_true', help='print bindings/resources; no assets, writes or vc')
    parser.add_argument('--list-targets', action='store_true')
    # Share only the actual worker input flags, keeping the exact checkpoint bindings fixed.
    template = worker.parser()
    for action in template._actions:
        if action.dest in ('help', 'target', 'check_args'):
            continue
        parser.add_argument(*action.option_strings, type=action.type, default=action.default)
    return parser.parse_args(argv)


def forwarded(args, target):
    values = ['--target', target]
    for key, value in vars(args).items():
        if key not in ('target', 'check_args', 'list_targets') and value is not None:
            values.extend(['--'+key.replace('_', '-'), str(value)])
    return values


def command(args, target, tag):
    digest = hashlib.sha256(f'{target}:{tag}'.encode()).hexdigest()[:12]
    name = f'mizar-ced-exit-{target}-{digest}'
    compute = shlex.join(['bash', 'mizar_ced_loop_exit_analysis/run.sh', 'evaluate', *forwarded(args, target)])
    return ['submit', '-p', 'pdgpu-3090', '-i', config.IMAGE, '-c', '8', '-m', '32G',
        '-g', '1', '-n', '1', '-j', name, '-d', str(config.ROOT), 'JOB=1:1',
        str(config.ROOT/'log'/f'mizar-ced-exit.{tag}.{target}.JOB.log'), '--cmd', compute]


def main(argv=None):
    args = parse_args(argv)
    targets = tuple(config.TARGETS) if args.target == 'all' else (args.target,)
    if args.list_targets:
        print(json.dumps({name: config.binding(name, args.route_base) for name in targets}, default=str, indent=2))
        return 0
    if args.check_args:
        for name in targets:
            print(json.dumps({'target': name, 'binding': config.binding(name, args.route_base),
                'questions': {'mmau': 1000, 'mmar': 1000}, 'readouts': config.TARGETS[name]['readouts'],
                'output': str(args.output_root/name), 'vc_args': command(args, name, 'check_args')},
                default=str, ensure_ascii=False))
        return 0
    # Validate all three inputs before enqueuing the first job. No Torch import.
    for name in targets:
        worker.preflight(worker.parser().parse_args(forwarded(args, name)))
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    log = config.ROOT/'log'
    log.mkdir(exist_ok=True)
    path = log/f'mizar-ced-exit.{tag}.submission.json'
    report = {'status': 'RUNNING', 'queue': 'pdgpu-3090', 'jobs': []}
    storage.write_json(path, report)
    for name in targets:
        item = {'target': name, 'status': 'FAILED', 'output': str(args.output_root/name)}
        try:
            command_args = command(args, name, tag)
            item['vc_args'] = command_args
            # Invoke through bash so the user's established vc shell function remains available.
            result = subprocess.run(['bash', '-lc', 'vc "$@"', 'mizar-ced-loop-exit', *command_args],
                cwd=config.ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
            item.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            item['status'] = 'SUBMITTED' if result.returncode == 0 else 'FAILED'
        except Exception as exc:
            item['error'] = repr(exc)
        report['jobs'].append(item)
        storage.write_json(path, report)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    report['status'] = 'SUBMITTED' if all(j['status'] == 'SUBMITTED' for j in report['jobs']) else 'FAILED'
    storage.write_json(path, report)
    print(json.dumps({'status': report['status'], 'submission_report': str(path)}), flush=True)
    return 0 if report['status'] == 'SUBMITTED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
