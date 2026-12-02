"""Submit two independent full benchmarks in the existing Mizar environment."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback

from samsone_stage1 import common
from . import arguments, preflight, comparison
from samsone_eval import data, scoring


def parse_args(argv=None):
    p = arguments.parser(__doc__, submission=True)
    args = p.parse_args(argv)
    if args.check_args and args.preflight_only:
        p.error('choose --check-args or --preflight-only')
    if args.dtype!='float32':p.error('original-comparison evaluation requires float32')
    if args.target == 'all' and any(getattr(args, key) for key in
                                  ('dataset_dir', 'metadata_json', 'parquet', 'audio_root', 'output_dir', 'evaluation_script')):
        p.error('all uses independent default datasets/scorers; use a single benchmark for these overrides')
    return args


def planned(args):
    jobs = []
    for task in ('mmau', 'mmar') if args.target == 'all' else (args.target,):
        job = copy.copy(args)
        job.benchmark = task
        if args.output_root:
            job.output_dir = args.output_root/args.dtype/task
        jobs.append(arguments.resolve(job))
    return jobs


def benchmark_argv(job):
    result = ['--benchmark', job.benchmark, '--dtype', job.dtype]
    for key in ('checkpoint', 'text_model_dir', 'whisper_dir', 'dataset_dir', 'metadata_json',
                'parquet', 'audio_root', 'output_dir', 'evaluation_script', 'reference_root'):
        value = getattr(job, key)
        if value is not None:
            result += ['--'+key.replace('_', '-'), str(value)]
    return result


def command(job, tag):
    digest = common.sha(dict(tag=tag, benchmark=job.benchmark, checkpoint=str(job.checkpoint), dtype=job.dtype))[:12]
    name = f'samsone356m-eval-{job.benchmark}-{job.dtype}-{digest}'
    log = common.ROOT/'log/samsone356m_eval'/f'{name}.JOB.log'
    compute = shlex.join(['bash', 'samsone356m_eval/run.sh', 'benchmark', *benchmark_argv(job)])
    return ['submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name,
            '-d', str(common.ROOT), 'JOB=1:1', str(log), '--cmd', compute]


def main(argv=None):
    args = parse_args(argv)
    jobs = planned(args)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if args.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job), vc_args=command(job, tag),
                                  protocol=arguments.protocol(job.dtype))))
        return 0
    folder = common.ROOT/'log/samsone356m_eval'
    folder.mkdir(parents=True, exist_ok=True)
    path = args.report or folder/(tag+'.submission.json')
    if path.exists():
        raise FileExistsError(path)
    report = dict(status='RUNNING', preflight=preflight.check(jobs[0]), jobs=[])
    common.write_json(path, report)
    for job in jobs:
        item = dict(benchmark=job.benchmark, status='FAILED', vc_attempted=False,
                    output_dir=str(job.output_dir), checkpoint=str(job.checkpoint))
        try:
            if report['preflight']['status'] != 'READY_FOR_GPU':
                raise RuntimeError('shared CPU/environment model preflight failed')
            _, audit, catalog = data.prepare(job)
            item.update(artifact_audit=audit, input_catalog_sha256=common.sha(catalog),
                        expected_rows=arguments.ROWS, prediction_key=scoring.prediction_key(job.evaluation_script))
            item['comparison']=comparison.check(job,catalog,item['prediction_key'])
            if args.preflight_only:
                item['status'] = 'READY_FOR_GPU'
            else:
                item.update(vc_attempted=True, vc_args=command(job, tag))
                completed = subprocess.run(['vc', *item['vc_args']], capture_output=True, text=True, check=False)
                item.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr,
                            status='SUBMITTED' if completed.returncode == 0 else 'FAILED')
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
