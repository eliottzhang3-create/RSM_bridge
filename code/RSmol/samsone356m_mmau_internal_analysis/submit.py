"""CPU subprocesses exit before vc submits independent single3090 jobs."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import sys
import traceback
from samsone_stage1 import common
from samsone356m_internal_common.configuration import forwarded
from . import config


def jobs(config, a):
    result = []
    for task, (variant, _) in config.TASKS.items():
        if a.target in ('all', task, variant):
            job = copy.copy(a)
            job.task = task
            result.append(config.resolve(job))
    return result


def command(config, task, path, tag):
    prefix = 'ca-branch' if config.BENCHMARK == 'mmar' else 'mmau-inner'
    name = prefix+'-'+task+'-'+common.sha((task, tag))[:10]
    return ['vc', 'submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name, '-d', str(common.ROOT), 'JOB=1:1',
            str(common.ROOT/'log'/config.NAME/(name+'.JOB.log')), '--cmd',
            shlex.join(['bash', config.NAME+'/run.sh', 'worker', '--admission-json', str(path)])]


def admit(config, job, path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    process = subprocess.run([sys.executable, '-B', '-m', config.NAME+'.preflight', *forwarded(job), '--report', str(path)],
                             env=env, capture_output=True, text=True)
    # A failed preflight normally writes the most useful report. Preserve it
    # even when its process exits1; previously the parent discarded traceback.
    if path.is_file():
        report = json.loads(path.read_text(encoding='utf-8'))
        if process.returncode or report.get('status') != 'READY_FOR_GPU':
            report.update(status='FAILED', returncode=process.returncode,
                          stdout=process.stdout, stderr=process.stderr, admission_report=str(path))
        return report
    return dict(status='FAILED', returncode=process.returncode, stdout=process.stdout,
                stderr=process.stderr, admission_report=str(path), error='preflight report was not written')


def _main(config, argv=None):
    p = config.parser(True)
    a = p.parse_args(argv)
    selected = jobs(config, a)
    variants = list(dict.fromkeys(j.variant for j in selected))
    if a.check_args and a.preflight_only:
        p.error('choose --check-args or --preflight-only')
    if (a.checkpoint is not None or a.provenance_checkpoint is not None) and len(variants) != 1:
        p.error('checkpoint/provenance overrides require a single model target')
    if a.report and a.report.exists():
        p.error('submission report already exists')
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    folder = common.ROOT/'log'/config.NAME
    if a.check_args:
        print(json.dumps(dict(status='PREVIEW_ONLY', tasks=[j.task for j in selected], gpu_jobs=len(selected),
            gpus_per_job=1, checkpoints={j.variant: str(j.checkpoint) for j in selected},
            provenance={j.variant: str(j.provenance_checkpoint) if j.provenance_checkpoint else None for j in selected},
            output_roots=sorted({str(j.output_root) for j in selected}), smoke_rows=a.smoke_rows,
            commands={j.task: command(config, j.task, folder/(tag+'.'+j.task+'.admission.json'), tag) for j in selected},
            protocol=config.protocol()), ensure_ascii=False))
        return 0
    common.offline()
    config.source_identity()
    folder.mkdir(parents=True, exist_ok=True)
    reportpath = a.report or folder/(tag+'.submission.json')
    report = dict(status='RUNNING', cpu={}, submissions={}, actual_submissions=0)
    accepted, shared, planpath = {}, None, a.audio_plan_json
    for variant in variants:
        job = copy.copy(next(j for j in selected if j.variant == variant))
        job.audio_plan_json = planpath
        cpu_path = folder/(tag+'.'+variant+'.cpu.json')
        try:
            entry = admit(config, job, cpu_path)
        except Exception as exc:
            entry = dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        if entry.get('status') == 'READY_FOR_GPU':
            if planpath is None:
                planpath = folder/(tag+'.audio_plan.json')
                common.write_json(planpath, entry['prepared_audio_plan'])
            b = entry['bindings']
            inputs = tuple(b[k] for k in ('catalog', 'prompts', 'audio_plan'))
            if shared is not None and shared != inputs:
                entry.update(status='FAILED', error='cross-model catalog/prompt/donor plan differs')
            else:
                shared = inputs
                accepted[variant] = b
        entry.pop('prepared_audio_plan', None)
        report['cpu'][variant] = entry
        common.write_json(reportpath, report)
    # The submitted comparison set is complete. A failed model admission does
    # not silently submit the other half as a different experiment.
    if len(accepted) != len(variants):
        report.update(status='FAILED', reason='CPU admission failed; no GPU jobs submitted')
        common.write_json(reportpath, report)
        print(json.dumps(dict(status='FAILED', report=str(reportpath), actual_submissions=0)))
        return 1
    for job in selected:
        job.audio_plan_json = planpath
        for k, v in accepted[job.variant].items():
            setattr(job, 'expected_'+k+'_sha256', v)
        path = folder/(tag+'.'+job.task+'.admission.json')
        doc = dict(schema=1, task=job.task, argv=forwarded(job), bindings=accepted[job.variant],
                   physical_gpus=1, source_sha256=config.source_identity())
        doc['seal'] = common.sha(doc)
        common.write_json(path, doc)
        item = dict(status='READY_FOR_GPU', admission_json=str(path))
        if not a.preflight_only:
            args = command(config, job.task, path, tag)
            report['actual_submissions'] += 1
            try:
                process = subprocess.run(args, capture_output=True, text=True)
                item.update(status='SUBMITTED' if process.returncode == 0 else 'FAILED',
                            returncode=process.returncode, stdout=process.stdout, stderr=process.stderr, vc_args=args)
            except Exception as exc:
                item.update(status='FAILED', error=repr(exc), vc_args=args)
        report['submissions'][job.task] = item
        common.write_json(reportpath, report)
    expected = 'READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    okay = all(s['status'] == expected for s in report['submissions'].values())
    report['status'] = expected if okay else 'FAILED'
    common.write_json(reportpath, report)
    print(json.dumps(dict(status=report['status'], report=str(reportpath), actual_submissions=report['actual_submissions'])), flush=True)
    return int(not okay)


def main(argv=None):
    return _main(config, argv)


if __name__ == "__main__":
    raise SystemExit(main())
