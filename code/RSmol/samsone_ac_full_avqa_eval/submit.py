"""Six independent model/benchmark jobs, one CPU preflight per selected model."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import traceback
from samsone_stage1 import common
from samsone_eval import data,scoring
from . import arguments,registry,preflight,comparison


def parse_args(argv=None):
    p=arguments.parser(__doc__,submission=True);a=p.parse_args(argv)
    if a.check_args and a.preflight_only:p.error('choose preview or CPU preflight')
    if a.dtype!='float32':p.error('original-comparison evaluation is fixed FP32')
    if a.model=='all' and a.checkpoint is not None:p.error('--checkpoint override requires a single --model')
    if (a.model=='all' or a.target=='all') and a.output_dir is not None:p.error('--output-dir requires one model/benchmark; use --output-root')
    if a.target=='all' and any(getattr(a,k) for k in ('dataset_dir','metadata_json','parquet','audio_root','evaluation_script')):
        p.error('single-benchmark data overrides require mmau or mmar target')
    return a


def planned(a):
    jobs=[]
    for model in registry.MODELS if a.model=='all' else (a.model,):
        for task in ('mmau','mmar') if a.target=='all' else (a.target,):
            job=copy.copy(a);job.model=model;job.benchmark=task
            jobs.append(arguments.resolve(job))
    return jobs


def command(job,tag):
    digest=common.sha(dict(tag=tag,model=job.model,task=job.benchmark,checkpoint=str(job.checkpoint)))[:10]
    name=f'samsone-acavqa-{job.model}-{job.benchmark}-{digest}'
    compute=shlex.join(['bash','samsone_ac_full_avqa_eval/run.sh','benchmark',*arguments.forwarded(job)])
    return ['submit','-p','pdgpu-4090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
            '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',
            str(common.ROOT/'log/samsone_ac_full_avqa_eval'/f'{name}.JOB.log'),'--cmd',compute]


def main(argv=None):
    a=parse_args(argv);jobs=planned(a);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+f'_{os.getpid()}'
    if a.check_args:
        for job in jobs:print(json.dumps(dict(binding=common.printable(job),vc_args=command(job,tag),protocol=arguments.protocol('float32'))))
        return 0
    folder=common.ROOT/'log/samsone_ac_full_avqa_eval';folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/f'{tag}.submission.json'
    if path.exists():raise FileExistsError(path)
    report=dict(status='RUNNING',preflights={},jobs=[])
    # A model failure is recorded independently; the other selected model can
    # still be preflighted/submitted. Each selected model is loaded only once.
    for job in jobs:
        if job.model not in report['preflights']:
            try:report['preflights'][job.model]=preflight.check(job)
            except Exception as exc:report['preflights'][job.model]=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
            common.write_json(path,report)
        item=dict(model=job.model,benchmark=job.benchmark,checkpoint=str(job.checkpoint),output_dir=str(job.output_dir),
                  status='FAILED',vc_attempted=False)
        try:
            ready=report['preflights'][job.model]
            if ready['status']!='READY_FOR_GPU':raise RuntimeError('this model CPU preflight failed')
            _,audit,catalog=data.prepare(job);key=scoring.prediction_key(job.evaluation_script)
            item.update(artifact_audit=audit,expected_rows=1000,comparison=comparison.check(job,catalog,key,
                        initial_sha256=ready['model']['initial_checkpoint_sha256']))
            if a.preflight_only:item['status']='READY_FOR_GPU'
            else:
                item.update(vc_attempted=True,vc_args=command(job,tag))
                result=subprocess.run(['vc',*item['vc_args']],capture_output=True,text=True,check=False)
                item.update(status='SUBMITTED' if result.returncode==0 else 'FAILED',returncode=result.returncode,
                            stdout=result.stdout,stderr=result.stderr)
        except Exception as exc:item.update(error=repr(exc),traceback=traceback.format_exc())
        report['jobs'].append(item);common.write_json(path,report);print(json.dumps(item,ensure_ascii=False),flush=True)
    expected='READY_FOR_GPU' if a.preflight_only else 'SUBMITTED'
    report['status']=expected if all(j['status']==expected for j in report['jobs']) else 'FAILED'
    common.write_json(path,report);print(json.dumps(dict(status=report['status'],submission_report=str(path))))
    return int(report['status']!=expected)


if __name__=='__main__':raise SystemExit(main())
