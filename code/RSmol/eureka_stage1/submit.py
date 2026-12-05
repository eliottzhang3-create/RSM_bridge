"""CPU preflight then vc submission into the established compute container."""
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import traceback
from eureka_audio import common, data, environment

def run_protocol(mode,limit):
    if mode=='eval':
        from eureka_eval import prompt
        return prompt.protocol(limit)
    return common.protocol(limit)

def parse_args(argv=None, mode='infer'):
    p = common.parser(__doc__)
    p.add_argument('target', choices=('all', 'mmau', 'mmar') if mode == 'eval' else ('all', 'mmau', 'mmar', 'audio'))
    p.add_argument('--output-root', type=Path)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--score-only', action='store_true')
    a = p.parse_args(argv)
    if a.check_args and (a.preflight_only or a.score_only):
        p.error('preview, preflight and score-only are exclusive')
    if a.preflight_only and a.score_only:
        p.error('preflight and score-only are exclusive')
    if a.score_only and mode != 'eval':
        p.error('score-only belongs to full eval')
    if a.target == 'all' and any(getattr(a, k) for k in
            ('dataset_dir', 'metadata_json', 'parquet', 'audio_root', 'evaluation_script', 'output_dir', 'audio', 'question')):
        p.error('all requires independent default datasets; use a single target for overrides')
    if a.output_root and a.output_dir:
        p.error('choose output-root or output-dir')
    return a

def planned(a, mode='infer'):
    jobs = []
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    for task in ('mmau', 'mmar') if a.target == 'all' else (a.target,):
        job = copy.copy(a); job.benchmark = task
        if a.output_root:
            job.output_dir = a.output_root/task
        if mode=='eval':
            from eureka_eval import prompt
            job=prompt.resolve(job)
        else: job=common.resolve(job,mode)
        if mode == 'infer' and a.output_dir is None and a.output_root is None:
            job.output_dir = job.output_dir/tag
        jobs.append(job)
    return jobs

def compute_argv(a):
    result = ['--benchmark', a.benchmark, '--max-new-tokens', str(a.max_new_tokens), '--samples', str(a.samples)]
    for key in ('model_dir', 'dataset_dir', 'metadata_json', 'parquet', 'audio_root',
                'evaluation_script', 'output_dir', 'audio', 'question', 'reference_root'):
        value = getattr(a, key)
        if value is not None:
            result += ['--'+key.replace('_', '-'), str(value)]
    return result

def command(a, tag, mode='infer'):
    name = f'eureka-{mode}-{a.benchmark}-{common.sha(dict(tag=tag, out=str(a.output_dir)))[:12]}'
    package, action = ('eureka_eval', 'benchmark') if mode == 'eval' else ('eureka_stage1', 'probe')
    compute = shlex.join(['bash', f'{package}/run.sh', action, *compute_argv(a)])
    return ['submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name, '-d', str(common.ROOT),
            'JOB=1:1', str(common.ROOT/f'log/eureka_{mode}'/f'{name}.JOB.log'), '--cmd', compute]

def main(argv=None, mode='infer'):
    a = parse_args(argv, mode)
    jobs = planned(a, mode)
    if mode=='eval':
        from eureka_eval import prompt as selected_data
    else: selected_data=data
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job), protocol=run_protocol(mode,job.max_new_tokens),
                                  vc_args=command(job, tag, mode))))
        return 0
    folder = common.ROOT/f'log/eureka_{mode}'
    folder.mkdir(parents=True, exist_ok=True)
    report_path = a.report or folder/(tag+'.submission.json')
    if report_path.exists():
        raise FileExistsError(report_path)
    report = dict(status='RUNNING', jobs=[])
    preflight = None
    for job in jobs:
        item = dict(benchmark=job.benchmark, output_dir=str(job.output_dir), status='FAILED', vc_attempted=False)
        try:
            if mode == 'eval' and not a.preflight_only and (job.output_dir/'run_config.json').exists():
                from eureka_eval import benchmark, storage
                # CPU-only validation is possible with the frozen records, even without weights/audio.
                with storage.output_lock(job.output_dir):
                    _, _, catalog = benchmark.stored(job)
                    journal = storage.Journal(job.output_dir, catalog, job.max_new_tokens)
                    if a.score_only or len(journal.rows) == 1000:
                        item['evaluation'] = benchmark.score_saved(job)
                        item['status'] = item['evaluation']['status']
                        report['jobs'].append(item); common.write_json(report_path, report)
                        print(json.dumps(item, ensure_ascii=False)); continue
            if a.score_only:
                raise ValueError('score-only requires complete saved results')
            if preflight is None:
                preflight = environment.preflight(job)
                report['preflight'] = preflight
            if preflight['status'] != 'READY_FOR_GPU':
                raise ValueError('CPU environment/asset preflight failed')
            _, audit, catalog = selected_data.prepare(job, mode)
            item.update(data_audit=audit, selected_rows=len(catalog), input_catalog_sha256=common.sha(catalog))
            if mode == 'eval':
                from eureka_eval import comparison
                item['comparison'] = comparison.check(job, catalog)
            if a.preflight_only:
                item['status'] = 'READY_FOR_GPU'
            else:
                item.update(vc_attempted=True, vc_args=command(job, tag, mode))
                completed = subprocess.run(['vc', *item['vc_args']], capture_output=True, text=True, check=False)
                item.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr,
                            status='SUBMITTED' if completed.returncode == 0 else 'FAILED')
        except Exception as exc:
            item.update(error=repr(exc), traceback=traceback.format_exc())
        report['jobs'].append(item)
        common.write_json(report_path, report)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    report['status'] = 'FAILED' if any(x['status'] == 'FAILED' for x in report['jobs']) else 'PASS' if all(
        x['status'] == 'PASS' for x in report['jobs']) else 'READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    common.write_json(report_path, report)
    print(json.dumps(dict(status=report['status'], submission_report=str(report_path))))
    return int(report['status'] == 'FAILED')

if __name__ == '__main__':
    raise SystemExit(main())
