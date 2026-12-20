"""Exactly one single3090 job; two CPU admissions finish before any vc call."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import sys
import traceback
from samsone_stage1 import common
from . import config


def parse(argv=None):
    p = config.parser(True); a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose preview or CPU-only admission')
    if a.target == 'all' and a.checkpoint is not None:
        p.error('--checkpoint requires one explicit model target')
    if a.report is not None and a.report.exists():
        p.error('submission report exists')
    return a


def jobs(a):
    result = []
    for model in config.MODELS:
        if a.target in ('all',model):
            job = copy.copy(a); job.model = model
            result.append(config.resolve(job))
    return result


def command(target,admission_path,tag):
    token = config.sha(dict(tag=tag,target=target))[:12]
    name = f'mesh-mmar-{target}-{token}'
    compute = shlex.join(['bash','samsone356m_mesh_mmar_analysis/run.sh','worker',
                         '--admission-json',str(admission_path)])
    return ['vc','submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(config.root()),'JOB=1:1',
        str(config.root()/'log/samsone356m_mesh_mmar_analysis'/f'{name}.JOB.log'),'--cmd',compute]


def admit(job,path):
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    result = subprocess.run([sys.executable,'-B','-m','samsone356m_mesh_mmar_analysis.preflight',
        *config.forwarded(job),'--report',str(path)],capture_output=True,text=True,env=env)
    if result.returncode != 0 or not path.is_file():
        return dict(status='FAILED',returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    report = json.loads(path.read_text(encoding='utf-8'))
    if report.get('status') != 'READY_FOR_GPU':
        return dict(status='FAILED',report=report)
    return report


def main(argv=None):
    a = parse(argv); selected = jobs(a)
    tag = datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    folder = config.root()/'log/samsone356m_mesh_mmar_analysis'
    admission_path = folder/f'{tag}.admission.json'
    if a.check_args:
        print(json.dumps(dict(status='PREVIEW_ONLY',models=[j.model for j in selected],
            checkpoints={j.model:str(j.checkpoint) for j in selected},
            output_root=str(selected[0].output_root),vc_args=command(a.target,admission_path,tag),
            total_gpu_jobs=1,total_simultaneous_gpus=1,protocol=config.protocol()),ensure_ascii=False))
        return 0
    config.parents(); folder.mkdir(parents=True,exist_ok=True)
    path = a.report or folder/f'{tag}.submission.json'
    report = dict(status='RUNNING',cpu={},vc_attempted=False)
    accepted = []; prompt_reference = None; catalog_reference = None
    for job in selected:
        try:
            item = admit(job,folder/f'{tag}.{job.model}.cpu.json')
        except Exception as exc:
            item = dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        report['cpu'][job.model] = item
        if item['status'] == 'READY_FOR_GPU':
            bindings = item['bindings']
            if ((prompt_reference is not None and bindings['prompts'] != prompt_reference)
                or (catalog_reference is not None and bindings['catalog'] != catalog_reference)):
                item.update(status='FAILED',error='cross-model prompt/catalog identity differs')
            else:
                prompt_reference,catalog_reference = bindings['prompts'],bindings['catalog']
                for key,value in bindings.items():
                    setattr(job,'expected_'+key+'_sha256',value)
                accepted.append(dict(model=job.model,argv=config.forwarded(job),bindings=bindings))
        common.write_json(path,report)
    # Every admit() is a completed subprocess, so no CPU model survives here.
    if accepted:
        document = dict(schema=1,jobs=accepted,source_sha256=config.source_identity(),
                        target=a.target,physical_gpus=1)
        document['seal'] = config.sha(document)
        common.write_json(admission_path,document)
        if not a.preflight_only:
            args = command(a.target,admission_path,tag)
            report.update(vc_attempted=True,vc_args=args)
            try:
                result = subprocess.run(args,capture_output=True,text=True)
                report.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
            except Exception as exc:
                report.update(returncode=-1,error=repr(exc),traceback=traceback.format_exc())
    okay = len(accepted) == len(selected) and (a.preflight_only or report.get('returncode') == 0)
    report.update(status=('READY_FOR_GPU' if a.preflight_only else 'SUBMITTED') if okay else 'FAILED',
                  admission_json=str(admission_path) if accepted else None,
                  total_gpu_jobs=int(report['vc_attempted']),total_simultaneous_gpus=int(report['vc_attempted']))
    common.write_json(path,report)
    print(json.dumps(dict(status=report['status'],report=str(path),**{k:report[k] for k in ('vc_attempted','total_gpu_jobs')})),flush=True)
    return int(not okay)


if __name__ == '__main__':
    raise SystemExit(main())
