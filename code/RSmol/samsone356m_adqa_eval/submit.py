"""Three independent single3090 jobs; admit one common input catalog before dispatch."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import arguments, data, preflight, registry, scoring


def parse_args(argv=None):
    p = arguments.parser(__doc__, submission=True)
    a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose preview or CPU preflight')
    if a.target == 'all' and (a.checkpoint is not None or a.output_dir is not None):
        p.error('--checkpoint/--output-dir requires one model; use --output-root for all')
    if a.report is not None and a.report.exists():
        p.error('submission report already exists')
    return a


def planned(a):
    jobs = []
    for key in registry.MODELS if a.target == 'all' else (a.target,):
        job = copy.copy(a); job.model = key
        jobs.append(arguments.resolve(job))
    return jobs


def command(job, tag):
    digest = common.sha(dict(tag=tag, model=job.model, checkpoint=str(job.checkpoint)))[:10]
    name = f'356m-adqa-{job.model}-{digest}'
    compute = shlex.join(['bash', 'samsone356m_adqa_eval/run.sh', 'benchmark', *arguments.forwarded(job)])
    return ['submit', '-p', 'pdgpu-3090', '-i', 'docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c', '8', '-m', '32G', '-g', '1', '-n', '1', '-j', name, '-d', str(common.ROOT), 'JOB=1:1',
            str(common.ROOT/'log/samsone356m_adqa_eval'/f'{name}.JOB.log'), '--cmd', compute]


def main(argv=None):
    a = parse_args(argv); jobs = planned(a)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job), vc_args=command(job, tag),
                                 protocol=arguments.protocol(), scoring=scoring.POLICY)))
        return 0
    folder = common.ROOT/'log/samsone356m_adqa_eval'; folder.mkdir(parents=True, exist_ok=True)
    path = a.report or folder/f'{tag}.submission.json'
    report = dict(status='RUNNING', jobs=[], common_dataset=None)
    try:
        _, audit, catalog = data.prepare(jobs[0])
        if a.expected_catalog_sha256 is not None and a.expected_catalog_sha256 != audit['catalog_sha256']:
            raise ValueError('explicit common input catalog binding differs')
        report['common_dataset'] = audit
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        if isinstance(exc, data.AdmissionError):
            report.update(admission_phase=exc.phase, admission_errors=exc.errors)
        report['jobs'] = [dict(model=j.model, status='FAILED', vc_attempted=False, error='common ADQA admission failed') for j in jobs]
        common.write_json(path, report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 1
    text_sha = None
    for job in jobs:
        item = dict(model=job.model, checkpoint=str(job.checkpoint), output_dir=str(job.output_dir),
                    status='FAILED', vc_attempted=False)
        try:
            if common.file_sha(job.metadata_json) != audit['metadata_sha256']:
                raise ValueError('metadata changed after common data admission')
            item['preflight'] = preflight.check(job, catalog)
            if item['preflight']['status'] != 'READY_FOR_GPU':
                raise ValueError('model CPU preflight failed')
            native_sha = item['preflight']['text']['native_prompt_sha256']
            if text_sha is not None and native_sha != text_sha:
                raise ValueError('models must receive identical normalized native prompt token IDs')
            text_sha = native_sha
            job.expected_catalog_sha256 = audit['catalog_sha256']
            job.expected_native_prompt_sha256 = native_sha
            item['expected_catalog_sha256'] = job.expected_catalog_sha256
            if a.preflight_only:
                item['status'] = 'READY_FOR_GPU'
            else:
                item.update(vc_attempted=True, vc_args=command(job, tag))
                result = subprocess.run(['vc', *item['vc_args']], capture_output=True, text=True, check=False)
                item.update(status='SUBMITTED' if result.returncode == 0 else 'FAILED', returncode=result.returncode,
                            stdout=result.stdout, stderr=result.stderr)
        except Exception as exc:
            item.update(error=repr(exc), traceback=traceback.format_exc())
            if isinstance(exc, data.AdmissionError):
                item.update(admission_phase=exc.phase, admission_errors=exc.errors)
        report['jobs'].append(item); common.write_json(path, report)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    expected = 'READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    report.update(status=expected if all(j['status'] == expected for j in report['jobs']) else 'FAILED',
                  common_native_prompt_sha256=text_sha)
    common.write_json(path, report)
    print(json.dumps(dict(status=report['status'], submission_report=str(path))), flush=True)
    return int(report['status'] != expected)


if __name__ == '__main__':
    raise SystemExit(main())
