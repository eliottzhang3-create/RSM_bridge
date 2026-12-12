"""Two CPU model loads, shared ADQA catalog, four independent single3090 jobs."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from samsone356m_adqa_eval.data import AdmissionError
from . import arguments,data,preflight,registry,runtime


def parse_args(argv=None):
    p=arguments.parser(__doc__,submission=True);a=p.parse_args(argv)
    if a.check_args and a.preflight_only:p.error('choose preview or CPU preflight')
    if a.target=='all' and any(getattr(a,k) is not None for k in
            ('checkpoint','dataset_dir','metadata_json','parquet','audio_root','evaluation_script','output_dir')):
        p.error('all uses two checkpoints and separate datasets; overrides require one target; use --output-root for all')
    if a.report is not None and a.report.exists():p.error('submission report already exists')
    return a


def planned(a):
    jobs=[]
    for key in registry.TARGETS if a.target=='all' else (a.target,):
        job=copy.copy(a);job.job_key=key
        job.step,job.benchmark=registry.TARGETS[key]
        jobs.append(arguments.resolve(job))
    return jobs


def command(job,tag):
    digest=common.sha(dict(tag=tag,task=job.benchmark,step=job.step,checkpoint=str(job.checkpoint)))[:10]
    name=f'356m-ln-{job.step}-{job.benchmark}-{digest}'
    compute=shlex.join(['bash','samsone356m_logitnorm_multistep_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone356m_logitnorm_multistep_eval'/f'{name}.JOB.log'),'--cmd',compute]


def dataset_key(job):
    return tuple(str(getattr(job,k)) for k in
        ('benchmark','dataset_dir','metadata_json','parquet','audio_root','evaluation_script','reference_root'))


def main(argv=None):
    a=parse_args(argv);jobs=planned(a)
    tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:
            print(json.dumps(dict(binding=common.printable(job),vc_args=command(job,tag),protocol=arguments.protocol(job.benchmark))))
        return 0
    folder=common.ROOT/'log/samsone356m_logitnorm_multistep_eval';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.submission.json'
    items=[dict(target=j.job_key,step=j.step,benchmark=j.benchmark,checkpoint=str(j.checkpoint),
                output_dir=str(j.output_dir),status='FAILED',vc_attempted=False) for j in jobs]
    report=dict(status='RUNNING',preflight={},jobs=items)
    catalogs={};catalog_errors={};prompt_hashes={}
    # Keep at most one CPU model alive. Each distinct checkpoint is loaded once.
    for step in dict.fromkeys(j.step for j in jobs):
        selected=[(j,item) for j,item in zip(jobs,items) if j.step==step]
        try:
            instance,report['preflight'][str(step)]=preflight.load(selected[0][0])
        except Exception as exc:
            report['preflight'][str(step)]=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            for _,item in selected:item.update(error='checkpoint CPU admission failed',preflight_step=step)
            common.write_json(path,report)
            continue
        try:
            for job,item in selected:
                key=dataset_key(job)
                try:
                    if key in catalog_errors:raise catalog_errors[key]
                    if key not in catalogs:
                        try:catalogs[key]=data.prepare(job)
                        except Exception as exc:
                            catalog_errors[key]=exc
                            raise
                    _,audit,catalog=catalogs[key]
                    if common.sha(data.assets(job))!=audit['assets_sha256']:
                        raise ValueError('metadata/scoring identity changed during shared CPU admission')
                    text=runtime.audit_inputs(instance,job,catalog)
                    item.update(dataset_audit=audit,text_audit=text)
                    if key in prompt_hashes and prompt_hashes[key]!=text['native_prompt_sha256']:
                        for other in items:
                            if other.get('dataset_audit',{}).get('catalog_sha256')==audit['catalog_sha256']:
                                other.update(status='FAILED',error='shared ADQA prompt token IDs differ between checkpoints')
                        raise ValueError('shared ADQA prompt token IDs differ between checkpoints')
                    prompt_hashes[key]=text['native_prompt_sha256']
                    actual=dict(catalog=audit['catalog_sha256'],native_prompt=text['native_prompt_sha256'],
                        assets=audit['assets_sha256'],checkpoint=report['preflight'][str(step)]['model']['checkpoint_sha256'],
                        source=arguments.source_identity())
                    for name,value in actual.items():
                        expected=getattr(job,'expected_'+name+'_sha256')
                        if expected is not None and expected!=value:raise ValueError('explicit submission identity differs: '+name)
                        setattr(job,'expected_'+name+'_sha256',value)
                    item['status']='READY_FOR_GPU'
                except Exception as exc:
                    item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
                    if isinstance(exc,AdmissionError):item.update(admission_phase=exc.phase,admission_errors=exc.errors)
                common.write_json(path,report)
        finally:
            del instance
    # All CPU checks and model releases precede any vc call.
    for job,item in zip(jobs,items):
        if item['status']=='READY_FOR_GPU' and not a.preflight_only:
            try:
                item.update(vc_attempted=True,vc_args=command(job,tag))
                result=subprocess.run(['vc',*item['vc_args']],capture_output=True,text=True,check=False)
                item.update(status='SUBMITTED' if result.returncode==0 else 'FAILED',
                    returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
            except Exception as exc:item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        common.write_json(path,report);print(json.dumps(item,ensure_ascii=False),flush=True)
    expected='READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    report['status']=expected if all(i['status']==expected for i in items) else 'FAILED'
    common.write_json(path,report)
    print(json.dumps(dict(status=report['status'],submission_report=str(path))),flush=True)
    return int(report['status']!=expected)


if __name__=='__main__':
    raise SystemExit(main())
