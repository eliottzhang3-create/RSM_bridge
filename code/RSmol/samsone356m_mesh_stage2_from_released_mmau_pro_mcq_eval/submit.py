"""One checkpoint per independent single3090 job; CPU admissions before vc."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import arguments, data, preflight, registry, runtime


def parse_args(argv=None):
    p = arguments.parser(__doc__, submission=True)
    a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose preview or CPU preflight')
    if a.target == 'all' and (a.checkpoint is not None or a.output_dir is not None):
        p.error('--checkpoint/--output-dir require exactly one model target')
    if a.report is not None and a.report.exists():
        p.error('submission report already exists')
    return a


def planned(a):
    jobs = []
    for model in registry.MODELS:
        if a.target not in ('all', model):
            continue
        job = copy.copy(a)
        job.job_key, job.model, job.benchmark = model, model, registry.BENCHMARK
        jobs.append(arguments.resolve(job))
    return jobs


def command(job, tag):
    token = common.sha(dict(tag=tag, model=job.model, checkpoint=str(job.checkpoint), output=str(job.output_dir)))[:10]
    name = f'356m-rel-s2-pro-{job.model}-{token}'
    compute = shlex.join(['bash','samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval'/job.model/f'{name}.JOB.log'),'--cmd',compute]


def dataset_key(job):
    return tuple(str(getattr(job,k)) for k in ('dataset_dir','manifest_dir','parquet','audio_root','audio_zip','evaluation_script'))


def main(argv=None):
    a = parse_args(argv); jobs = planned(a)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job), vc_args=command(job,tag), protocol=arguments.protocol())))
        return 0
    arguments.verify_parents()
    folder = common.ROOT/'log/samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval'/a.target
    folder.mkdir(parents=True,exist_ok=True)
    for job in jobs:
        (folder.parent/job.model).mkdir(parents=True,exist_ok=True)
    path = a.report or folder/f'{tag}.submission.json'
    items = [dict(target=j.model, model=j.model, checkpoint=str(j.checkpoint), output_dir=str(j.output_dir),
                  status='FAILED',vc_attempted=False) for j in jobs]
    report = dict(status='RUNNING',preflight={},jobs=items)
    datasets, dataset_errors, prompt_references = {}, {}, {}
    for job,item in zip(jobs,items):
        instance = None
        try:
            key = dataset_key(job)
            if key in dataset_errors:
                raise dataset_errors[key]
            if key not in datasets:
                try:
                    datasets[key] = data.prepare(job)
                except Exception as exc:
                    dataset_errors[key] = exc
                    raise
            _,audit,catalog = datasets[key]
            instance, model_report = preflight.load(job)
            report['preflight'][job.model] = model_report
            if data.assets(job) != audit['assets']:
                raise ValueError('shared admitted data/scorer changed')
            text = runtime.audit_inputs(instance,job,catalog)
            if prompt_references.setdefault(key,text['native_prompt_sha256']) != text['native_prompt_sha256']:
                raise ValueError('native prompt admission identity changed')
            item.update(dataset_audit=audit,text_audit=text)
            actual = dict(catalog=audit['catalog_sha256'],native_prompt=text['native_prompt_sha256'],
                assets=audit['assets_sha256'],checkpoint=model_report['model']['checkpoint_sha256'],source=arguments.source_identity())
            for name,value in actual.items():
                expected = getattr(job,'expected_'+name+'_sha256')
                if expected is not None and expected != value:
                    raise ValueError('explicit CPU binding differs: '+name)
                setattr(job,'expected_'+name+'_sha256',value)
            item['status'] = 'READY_FOR_GPU'
        except Exception as exc:
            item.update(error=repr(exc),traceback=traceback.format_exc())
            report['preflight'].setdefault(job.model,dict(status='FAILED',error=repr(exc)))
            if isinstance(exc,data.AdmissionError):
                item.update(admission_phase=exc.phase,admission_errors=exc.errors)
        finally:
            del instance
        common.write_json(path,report)
    # Every CPU model is released before the single GPU job can be submitted.
    for job,item in zip(jobs,items):
        if item['status'] == 'READY_FOR_GPU' and not a.preflight_only:
            try:
                item.update(vc_attempted=True,vc_args=command(job,tag))
                result = subprocess.run(['vc',*item['vc_args']],capture_output=True,text=True,check=False)
                item.update(status='SUBMITTED' if result.returncode == 0 else 'FAILED',returncode=result.returncode,
                            stdout=result.stdout,stderr=result.stderr)
            except Exception as exc:
                item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        common.write_json(path,report)
        print(json.dumps(item,ensure_ascii=False),flush=True)
    expected = 'READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    report['status'] = expected if all(i['status']==expected for i in items) else 'FAILED'
    common.write_json(path,report)
    print(json.dumps(dict(status=report['status'],submission_report=str(path))),flush=True)
    return int(report['status'] != expected)


if __name__ == '__main__':
    raise SystemExit(main())
