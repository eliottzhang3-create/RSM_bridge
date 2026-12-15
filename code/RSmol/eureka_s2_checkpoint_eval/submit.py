"""Two CPU model restores then six independent single3090 jobs, or any subset."""
import copy
from datetime import datetime
import gc
import json
import os
import shlex
import subprocess
import traceback
from eureka_audio import common
from . import arguments,registry


def planned(a):
    models=tuple(registry.MODELS) if a.model=='all' else (a.model,)
    tasks=tuple(registry.ROWS) if a.benchmark=='all' else (a.benchmark,)
    if len(models)*len(tasks)>1 and any(getattr(a,k) is not None for k in
        ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script','output_dir')):
        raise ValueError('dataset/output-dir overrides require one target; use output-root for all')
    jobs=[]
    for model in models:
        for task in tasks:
            job=copy.copy(a);job.model=model;job.benchmark=task;jobs.append(arguments.resolve(job))
    return jobs


def command(job,tag):
    name=f'eureka-s2-{job.model}-{job.benchmark}-{common.sha(dict(tag=tag,out=str(job.output_dir)))[:10]}'
    compute=shlex.join(['bash','eureka_s2_checkpoint_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
        str(common.ROOT/'log/eureka_s2_checkpoint_eval'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    p=arguments.parser(submission=True);a=p.parse_args(argv)
    if sum((a.check_args,a.preflight_only,a.score_only))>1:p.error('preview, preflight and score-only are exclusive')
    jobs=planned(a);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:print(json.dumps(dict(binding=common.printable(job),vc_args=command(job,tag),protocol=arguments.protocol())))
        return 0
    from . import benchmark,data,loading,runtime,storage
    if a.score_only:
        failed=False
        for job in jobs:
            report=benchmark.execute(job);print(json.dumps(report,ensure_ascii=False));failed|=report['status']!='PASS'
        return int(failed)
    path=common.ROOT/'log/eureka_s2_checkpoint_eval'/f'{tag}.submission.json'
    items=[dict(model=j.model,benchmark=j.benchmark,checkpoint=str(j.checkpoint),output_dir=str(j.output_dir),
                status='FAILED',vc_attempted=False) for j in jobs]
    report=dict(status='RUNNING',preflight={},jobs=items)
    catalogs={};errors={};prompt_hashes={}
    for model in dict.fromkeys(j.model for j in jobs):
        selected=[(j,item) for j,item in zip(jobs,items) if j.model==model]
        instance=None
        try:
            instance,load_report=loading.load(selected[0][0],'cpu')
            report['preflight'][model]=load_report
            for job,item in selected:
                try:
                    key=tuple(str(getattr(job,n)) for n in ('benchmark','dataset_dir','metadata_json','parquet','audio_root','evaluation_script'))
                    if key in errors:raise errors[key]
                    if key not in catalogs:
                        try:catalogs[key]=data.prepare(job)
                        except Exception as exc:errors[key]=exc;raise
                    _,audit,catalog=catalogs[key]
                    if data.assets(job)!=audit['assets']:raise ValueError('dataset assets changed during CPU admission')
                    prompt=runtime.audit_inputs(instance,catalog)
                    if key in prompt_hashes and prompt_hashes[key]!=prompt['sha256']:
                        raise ValueError('two models must use identical native prompt tokenization')
                    prompt_hashes[key]=prompt['sha256']
                    bound=benchmark.identity(job,load_report,audit,prompt)
                    for n,value in bound['bindings'].items():setattr(job,'expected_'+n+'_sha256',value)
                    item.update(status='READY_FOR_GPU',bindings=bound['bindings'],input_rows=len(catalog),prompt=prompt)
                    # Finished targets need no GPU submission even on ordinary rerun.
                    if (job.output_dir/'run_config.json').is_file():
                        with storage.output_lock(job.output_dir):
                            _,_,saved_catalog=benchmark.saved(job)
                            journal=storage.Journal(job.output_dir,saved_catalog,512)
                            if len(journal.rows)==registry.ROWS[job.benchmark]:
                                item.update(status='PASS',evaluation=benchmark.score_saved(job))
                except Exception as exc:item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        except Exception as exc:
            report['preflight'][model]=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            for _,item in selected:item.update(error='checkpoint CPU admission failed')
        finally:
            del instance;gc.collect()
            common.write_json(path,report)
    # CPU checks and model releases always precede every vc mutation.
    for job,item in zip(jobs,items):
        if item['status']=='READY_FOR_GPU' and not a.preflight_only:
            try:
                item.update(vc_attempted=True,vc_args=command(job,tag))
                r=subprocess.run(['vc',*item['vc_args']],capture_output=True,text=True,check=False)
                item.update(status='SUBMITTED' if r.returncode==0 else 'FAILED',returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
            except Exception as exc:item.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        print(json.dumps(item,ensure_ascii=False),flush=True);common.write_json(path,report)
    report['status']='FAILED' if any(x['status']=='FAILED' for x in items) else 'PASS' if all(x['status']=='PASS' for x in items) else 'READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    common.write_json(path,report);print(json.dumps(dict(status=report['status'],submission_report=str(path))))
    return int(report['status']=='FAILED')


if __name__=='__main__':raise SystemExit(main())
