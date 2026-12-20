"""Two separate CPU model loads followed by six independent single3090 jobs."""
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
    if a.target in ('all', *registry.MODELS) and any(getattr(a,k) is not None for k in
            ('checkpoint','dataset_dir','metadata_json','parquet','audio_root','evaluation_script','output_dir')):
        p.error('grouped targets use separate registered models/datasets; overrides require a single model-benchmark target; use --output-root for groups')
    if a.report is not None and a.report.exists():p.error('submission report already exists')
    return a


def planned(a):
    jobs=[]
    for key in registry.selected(a.target):
        job=copy.copy(a);job.job_key=key
        job.model,job.step,job.benchmark=registry.TARGETS[key]
        jobs.append(arguments.resolve(job))
    return jobs


def command(job,tag):
    digest=common.sha(dict(tag=tag,model=job.model,task=job.benchmark,step=job.step,checkpoint=str(job.checkpoint)))[:10]
    name=f'134m-spri-sft-{job.model}-{job.step}-{job.benchmark}-{digest}'
    compute=shlex.join(['bash','samsone_spri_sft_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone_spri_sft_eval'/f'{name}.JOB.log'),'--cmd',compute]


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
    folder=common.ROOT/'log/samsone_spri_sft_eval';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.submission.json'
    items=[dict(target=j.job_key,model=j.model,step=j.step,benchmark=j.benchmark,checkpoint=str(j.checkpoint),
                output_dir=str(j.output_dir),status='FAILED',vc_attempted=False) for j in jobs]
    report=dict(status='RUNNING',preflight={},jobs=items)
    catalogs={};catalog_errors={}; common_text={}
    # Same step numbers never identify a model: group by (model, checkpoint path).
    # Keep at most one CPU model alive. Each distinct checkpoint is loaded once.
    for model_key in dict.fromkeys((j.model,str(j.checkpoint)) for j in jobs):
        model_name=model_key[0]
        selected=[(j,item) for j,item in zip(jobs,items) if (j.model,str(j.checkpoint))==model_key]
        try:
            instance,report['preflight'][model_name]=preflight.load(selected[0][0])
        except Exception as exc:
            report['preflight'][model_name]=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            for _,item in selected:item.update(error='checkpoint CPU admission failed',preflight_model=model_name)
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
                    text_sha=text['native_prompt_sha256']
                    if key in common_text and common_text[key]!=text_sha:
                        raise ValueError('loop/nonloop native prompt tokens differ for the same benchmark')
                    common_text[key]=text_sha
                    item.update(dataset_audit=audit,text_audit=text)
                    actual=dict(catalog=audit['catalog_sha256'],native_prompt=text['native_prompt_sha256'],
                        assets=audit['assets_sha256'],checkpoint=report['preflight'][model_name]['model']['checkpoint_sha256'],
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
