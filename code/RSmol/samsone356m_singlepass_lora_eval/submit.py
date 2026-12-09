"""One model CPU load, three independently admitted single3090 benchmark jobs."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from samsone356m_adqa_eval.data import AdmissionError
from . import arguments, data, preflight, registry, runtime


def parse_args(argv=None):
    p = arguments.parser(__doc__, submission=True); a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose preview or CPU preflight')
    if a.target == 'all' and any(getattr(a,k) is not None for k in
            ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script','output_dir')):
        p.error('all uses independent datasets; per-dataset overrides require one benchmark; use --output-root for all')
    if a.report is not None and a.report.exists():
        p.error('submission report already exists')
    return a


def planned(a):
    jobs = []
    for task in registry.ROWS if a.target == 'all' else (a.target,):
        job = copy.copy(a); job.benchmark = task
        jobs.append(arguments.resolve(job))
    return jobs


def command(job, tag):
    digest = common.sha(dict(tag=tag, task=job.benchmark, checkpoint=str(job.checkpoint)))[:10]
    name = f'356m-singlepass-{job.benchmark}-{digest}'
    compute = shlex.join(['bash','samsone356m_singlepass_lora_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone356m_singlepass_lora_eval'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    a = parse_args(argv); jobs = planned(a)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job), vc_args=command(job, tag), protocol=arguments.protocol(job.benchmark))))
        return 0
    folder = common.ROOT/'log/samsone356m_singlepass_lora_eval'; folder.mkdir(parents=True, exist_ok=True)
    path = a.report or folder/f'{tag}.submission.json'
    report = dict(status='RUNNING', preflight=None, jobs=[])
    try:
        instance, report['preflight'] = preflight.load(jobs[0])
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc(),
            jobs=[dict(benchmark=j.benchmark,status='FAILED',vc_attempted=False,error='shared model CPU admission failed') for j in jobs])
        common.write_json(path, report); print(json.dumps(report, ensure_ascii=False), flush=True)
        return 1
    # Check every catalog before releasing this one shared CPU model.
    for job in jobs:
        item = dict(benchmark=job.benchmark, checkpoint=str(job.checkpoint), output_dir=str(job.output_dir),
                    status='FAILED', vc_attempted=False)
        try:
            _, audit, catalog = data.prepare(job)
            text = runtime.audit_inputs(instance, job, catalog)
            item.update(dataset_audit=audit, text_audit=text)
            actual = dict(catalog=audit['catalog_sha256'], native_prompt=text['native_prompt_sha256'],
                assets=audit['assets_sha256'], checkpoint=report['preflight']['model']['checkpoint_sha256'],
                source=arguments.source_identity())
            for key, value in actual.items():
                expected = getattr(job, 'expected_'+key+'_sha256')
                if expected is not None and expected != value:
                    raise ValueError('explicit submission identity differs: '+key)
                setattr(job, 'expected_'+key+'_sha256', value)
            item['status'] = 'READY_FOR_GPU'
        except Exception as exc:
            item.update(error=repr(exc), traceback=traceback.format_exc())
            if isinstance(exc, AdmissionError):
                item.update(admission_phase=exc.phase, admission_errors=exc.errors)
        report['jobs'].append(item); common.write_json(path, report)
    del instance
    for job, item in zip(jobs, report['jobs']):
        if item['status'] == 'READY_FOR_GPU' and not a.preflight_only:
            try:
                item.update(vc_attempted=True, vc_args=command(job, tag))
                result = subprocess.run(['vc',*item['vc_args']], capture_output=True, text=True, check=False)
                item.update(status='SUBMITTED' if result.returncode == 0 else 'FAILED',
                            returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            except Exception as exc:
                item.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        common.write_json(path, report); print(json.dumps(item, ensure_ascii=False), flush=True)
    expected = 'READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    report['status'] = expected if all(j['status']==expected for j in report['jobs']) else 'FAILED'
    common.write_json(path, report)
    print(json.dumps(dict(status=report['status'], submission_report=str(path))), flush=True)
    return int(report['status'] != expected)


if __name__ == '__main__':
    raise SystemExit(main())
