"""Submit stage-one probes only after functional checks in mellow_c8204d8."""
from __future__ import annotations

import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import traceback

from . import common, dataset, preflight


def parse_args(argv=None):
    p = common.parser(__doc__)
    p.add_argument('target', choices=('all', 'mmau', 'mmar'))
    common.add_probe_args(p)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args(argv)
    if args.check_args and args.preflight_only:
        p.error('choose --check-args or --preflight-only')
    if args.target == 'all' and any(getattr(args, k) for k in ('dataset_dir', 'metadata_json', 'parquet', 'audio_root', 'output_dir')):
        p.error('all uses independent default datasets; use a single task for dataset/output-dir overrides, or --output-root')
    if not 1 <= args.samples <= 20:
        p.error('stage one supports 1..20 samples')
    return args


def planned(args):
    jobs = []
    for task in ('mmau', 'mmar') if args.target == 'all' else (args.target,):
        job = copy.copy(args)
        job.benchmark = task
        if args.output_root:
            job.output_dir = args.output_root/args.dtype/task
        jobs.append(common.resolve(job))
    return jobs


def probe_argv(job):
    argv = ['--benchmark', job.benchmark, '--checkpoint', str(job.checkpoint),
            '--text-model-dir', job.text_model_dir, '--whisper-dir', job.whisper_dir,
            '--dtype', job.dtype, '--samples', str(job.samples), '--output-dir', str(job.output_dir),
            '--dataset-dir', str(job.dataset_dir), '--metadata-json', str(job.metadata_json),
            '--audio-root', str(job.audio_root)]
    if job.parquet:
        argv += ['--parquet', str(job.parquet)]
    return argv


def command(job, tag):
    digest = common.sha(dict(tag=tag, task=job.benchmark, dtype=job.dtype, checkpoint=str(job.checkpoint)))[:12]
    name = f'samsone1-{job.benchmark}-{job.dtype}-{digest}'
    if len(name) >= 60:
        raise ValueError('cluster job name is too long')
    log = common.ROOT/'log/samsone_stage1'/f'{name}.JOB.log'
    compute = shlex.join(['bash', 'samsone_stage1/run.sh', 'probe', *probe_argv(job)])
    return ['submit', '-p', 'pdgpu-4090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name,
            '-d', str(common.ROOT), 'JOB=1:1', str(log), '--cmd', compute]


def main(argv=None):
    args = parse_args(argv)
    jobs = planned(args)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if args.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job), vc_args=command(job, tag),
                                  protocol=common.protocol(job.dtype))))
        return 0
    folder = common.ROOT/'log/samsone_stage1'
    folder.mkdir(parents=True, exist_ok=True)
    path = args.report or folder/(tag+'.submission.json')
    if path.exists():
        raise FileExistsError(path)
    report = dict(status='RUNNING', environment_policy='existing_mellow_c8204d8_first_no_install',
                  preflight=preflight.check(jobs[0]), jobs=[])
    common.write_json(path, report)
    for job in jobs:
        item = dict(benchmark=job.benchmark, status='FAILED', vc_attempted=False,
                    output_dir=str(job.output_dir), checkpoint=str(job.checkpoint))
        try:
            if report['preflight']['status'] != 'READY_FOR_GPU':
                raise RuntimeError('CPU/environment preflight failed; see preflight details')
            samples = dataset.select(job)
            item['selection'] = dict(count=len(samples), ids=[s['id'] for s in samples],
                                     input_identity=dataset.identity(samples))
            if args.preflight_only:
                item['status'] = 'READY_FOR_GPU'
            else:
                item.update(vc_args=command(job, tag), vc_attempted=True)
                result = subprocess.run(['vc', *item['vc_args']], capture_output=True, text=True, check=False)
                item.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
                            status='SUBMITTED' if result.returncode == 0 else 'FAILED')
        except Exception as exc:
            item.update(error=repr(exc), traceback=traceback.format_exc())
        report['jobs'].append(item)
        common.write_json(path, report)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    expected = 'READY_FOR_GPU' if args.preflight_only else 'SUBMITTED'
    report['status'] = expected if all(j['status'] == expected for j in report['jobs']) else 'FAILED'
    common.write_json(path, report)
    print(json.dumps(dict(status=report['status'], submission_report=str(path))))
    return int(report['status'] != expected)


if __name__ == '__main__':
    raise SystemExit(main())
