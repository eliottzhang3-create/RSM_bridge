"""CPU model/input admission, then independent exact-model one3090 jobs."""
import copy
from datetime import datetime
import gc
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from . import arguments, config, data


def planned(a):
    jobs=[]
    for dataset in config.ROWS if a.target=='all' else (a.target,):
        for model in config.MODELS if a.model=='all' else (a.model,):
            job=copy.copy(a);job.dataset=dataset;job.model=model
            jobs.append(arguments.resolve(job))
    return jobs


def command(job,tag):
    name=f'356m-loopdiag-{job.dataset}-{job.model}-'+common.sha(dict(tag=tag,dataset=job.dataset,model=job.model))[:8]
    compute=shlex.join(['bash','samsone356m_loop_adqa_mmar_analysis/run.sh','worker',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/samsone356m_loop_adqa_mmar_analysis'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    p=arguments.parser(submission=True);a=p.parse_args(argv)
    if a.check_args and a.preflight_only:p.error('choose preview or CPU admission')
    if a.target=='all' and any(getattr(a,k) is not None for k in ('dataset_dir','metadata_json','audio_root','evaluation_script','output_dir','native_source_dir')):
        p.error('all datasets require their independent defaults; use --output-root')
    if a.model=='all' and (a.checkpoint is not None or a.native_source_dir is not None or a.output_dir is not None):
        p.error('model-specific checkpoint/source/output overrides require one --model')
    if a.report is not None and a.report.exists():p.error('submission report exists')
    jobs=planned(a);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:print(json.dumps(dict(binding=common.printable(job),vc_args=command(job,tag),protocol=config.protocol())))
        return 0
    from . import environment, runtime
    folder=common.ROOT/'log/samsone356m_loop_adqa_mmar_analysis';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.submission.json'
    report=dict(status='RUNNING',jobs=[dict(dataset=j.dataset,model=j.model,status='NOT_ADMITTED',vc_attempted=False,
        checkpoint=str(j.checkpoint),output_dir=str(j.output_dir)) for j in jobs])
    try:
        report['environment']=environment.check()
        if report['environment']['status']!='ENVIRONMENT_READY':raise RuntimeError('existing environment failed functional checks')
        catalogs={}
        for dataset in dict.fromkeys(j.dataset for j in jobs):
            try:catalogs[dataset]=data.prepare(next(j for j in jobs if j.dataset==dataset))
            except Exception as exc:
                for item in report['jobs']:
                    if item['dataset']==dataset:
                        item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
                        if hasattr(exc,'errors'):item['admission_errors']=exc.errors
        for model in dict.fromkeys(j.model for j in jobs):
            selected=[(j,item) for j,item in zip(jobs,report['jobs']) if j.model==model and item['status']=='NOT_ADMITTED']
            if not selected:continue
            runner=None
            try:
                runner,audit=runtime.construct(selected[0][0],device='cpu')
                for job,item in selected:
                    try:
                        catalog,input_audit=catalogs[job.dataset]
                        _,text=data.audit_prompts(runner.instance,catalog)
                        values=dict(source=config.source_identity(),catalog=input_audit['catalog_sha256'],
                            assets=input_audit['assets_sha256'],prompts=text['prompts_sha256'],checkpoint=audit['checkpoint_sha256'],
                            model_assets=config.model_assets(audit))
                        for key,value in values.items():
                            expected=getattr(job,'expected_'+key+'_sha256')
                            if expected is not None and expected!=value:raise ValueError('explicit submission identity differs: '+key)
                            setattr(job,'expected_'+key+'_sha256',value)
                        item.update(status='READY_FOR_GPU',input_audit=input_audit,text_audit=text,model_audit=audit)
                    except Exception as exc:
                        item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
                        if hasattr(exc,'errors'):item['admission_errors']=exc.errors
            except Exception as exc:
                for _,item in selected:item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            finally:
                del runner;gc.collect()
            common.write_json(path,report)
        for job,item in zip(jobs,report['jobs']):
            if item['status']=='READY_FOR_GPU' and not a.preflight_only:
                try:
                    item.update(vc_attempted=True,vc_args=command(job,tag))
                    completed=subprocess.run(['vc',*item['vc_args']],capture_output=True,text=True,check=False)
                    item.update(status='SUBMITTED' if completed.returncode==0 else 'FAILED',returncode=completed.returncode,
                        stdout=completed.stdout,stderr=completed.stderr)
                except Exception as exc:item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            common.write_json(path,report);print(json.dumps(item,ensure_ascii=False),flush=True)
        expected='READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
        report['status']=expected if all(i['status']==expected for i in report['jobs']) else 'FAILED'
    except Exception as exc:
        report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        for item in report['jobs']:
            if item['status']=='NOT_ADMITTED':item.update(status='FAILED',error='shared admission failed')
    common.write_json(path,report);print(json.dumps(dict(status=report['status'],submission_report=str(path))),flush=True)
    return int(report['status'] not in ('SUBMITTED','READY_FOR_GPU'))


if __name__=='__main__':raise SystemExit(main())
