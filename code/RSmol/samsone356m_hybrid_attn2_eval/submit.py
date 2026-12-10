"""Two sequential CPU model loads; six independently admitted single3090 jobs."""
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
    if a.model=='all' and a.checkpoint is not None:p.error('--checkpoint requires one --model')
    if (a.model=='all' or a.target=='all') and a.output_dir is not None:p.error('--output-dir requires one model/dataset; use --output-root')
    if a.target=='all' and any(getattr(a,k) is not None for k in ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script')):
        p.error('dataset overrides require one benchmark target')
    if a.report is not None and a.report.exists():p.error('submission report already exists')
    return a


def planned(a):
    jobs=[]
    for key in registry.MODELS if a.model=='all' else (a.model,):
        for task in registry.ROWS if a.target=='all' else (a.target,):
            job=copy.copy(a);job.model=key;job.benchmark=task;jobs.append(arguments.resolve(job))
    return jobs


def command(job,tag):
    digest=common.sha(dict(tag=tag,model=job.model,task=job.benchmark,checkpoint=str(job.checkpoint)))[:10]
    name=f'356m-nested-{job.model}-{job.benchmark}-{digest}'
    compute=shlex.join(['bash','samsone356m_hybrid_attn2_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone356m_hybrid_attn2_eval'/f'{name}.JOB.log'),'--cmd',compute]


def failed(exc):
    value=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    if isinstance(exc,AdmissionError):value.update(admission_phase=exc.phase,admission_errors=exc.errors)
    return value


def main(argv=None):
    a=parse_args(argv);jobs=planned(a);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for j in jobs:print(json.dumps(dict(binding=common.printable(j),vc_args=command(j,tag),protocol=arguments.protocol(j.benchmark))))
        return 0
    folder=common.ROOT/'log/samsone356m_hybrid_attn2_eval';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.submission.json'
    report=dict(status='RUNNING',datasets={},preflights={},jobs=[]);prepared={}
    # Inputs/reference checks are model-independent; admit each full dataset once.
    for job in jobs:
        task=job.benchmark
        if task in report['datasets']:continue
        try:
            _,audit,catalog=data.prepare(job);prepared[task]=(audit,catalog)
            report['datasets'][task]=dict(status='PASS',dataset_audit=audit)
        except Exception as exc:report['datasets'][task]=failed(exc)
        common.write_json(path,report)
    prompt_sha={}
    for key in dict.fromkeys(j.model for j in jobs):
        selected=[j for j in jobs if j.model==key]
        eligible=[j for j in selected if j.benchmark in prepared]
        if eligible:
            try:
                instance,model_preflight=preflight.load(eligible[0]);report['preflights'][key]=model_preflight
            except Exception as exc:report['preflights'][key]=failed(exc)
        else:report['preflights'][key]=dict(status='FAILED',error='no admitted selected dataset')
        for job in selected:
            item=dict(model=key,benchmark=job.benchmark,checkpoint=str(job.checkpoint),output_dir=str(job.output_dir),status='FAILED',vc_attempted=False)
            try:
                if job.benchmark not in prepared:raise RuntimeError('common dataset/reference admission failed')
                if report['preflights'][key]['status']!='READY_FOR_GPU':raise RuntimeError('this model CPU admission failed')
                audit,catalog=prepared[job.benchmark];text=runtime.audit_inputs(instance,job,catalog)
                previous=prompt_sha.setdefault(job.benchmark,text['native_prompt_sha256'])
                if previous!=text['native_prompt_sha256']:raise ValueError('two models have different native prompt token identities')
                actual=dict(catalog=audit['catalog_sha256'],native_prompt=text['native_prompt_sha256'],assets=audit['assets_sha256'],
                    checkpoint=report['preflights'][key]['model']['checkpoint_sha256'],source=arguments.source_identity())
                for name,value in actual.items():
                    expected=getattr(job,'expected_'+name+'_sha256')
                    if expected is not None and expected!=value:raise ValueError('explicit submission binding differs: '+name)
                    setattr(job,'expected_'+name+'_sha256',value)
                item.update(status='READY_FOR_GPU',dataset_audit=audit,text_audit=text)
            except Exception as exc:item.update(failed(exc))
            report['jobs'].append(item);common.write_json(path,report)
        if eligible and report['preflights'][key]['status']=='READY_FOR_GPU':del instance
    for job,item in zip(jobs,report['jobs']):
        if item['status']=='READY_FOR_GPU' and not a.preflight_only:
            try:
                item.update(vc_attempted=True,vc_args=command(job,tag))
                result=subprocess.run(['vc',*item['vc_args']],capture_output=True,text=True,check=False)
                item.update(status='SUBMITTED' if result.returncode==0 else 'FAILED',returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
            except Exception as exc:item.update(failed(exc))
        common.write_json(path,report);print(json.dumps(item,ensure_ascii=False),flush=True)
    expected='READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    report['status']=expected if all(j['status']==expected for j in report['jobs']) else 'FAILED'
    common.write_json(path,report);print(json.dumps(dict(status=report['status'],submission_report=str(path))),flush=True)
    return int(report['status']!=expected)


if __name__=='__main__':
    raise SystemExit(main())
