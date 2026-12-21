"""CPU models finish and release before one single3090 compute-node submission."""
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

def command(target,admission,tag):
    name='mesh-loop-'+target+'-'+config.sha(dict(target=target,tag=tag))[:12]
    compute=shlex.join(['bash',config.NAME+'/run.sh','worker','--admission-json',str(admission)])
    return ['vc','submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
        '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(config.root()),'JOB=1:1',
        str(config.root()/'log'/config.NAME/(name+'.JOB.log')),'--cmd',compute]

def jobs(a):
    result=[]
    for variant in config.MODELS:
        if a.target in ('all',variant):
            job=copy.copy(a);job.variant=variant;result.append(config.resolve(job))
    return result

def admit(job,path):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    result=subprocess.run([sys.executable,'-B','-m',config.NAME+'.preflight',*config.forwarded(job),'--report',str(path)],
        capture_output=True,text=True,env=env)
    if result.returncode or not path.is_file(): return dict(status='FAILED',returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
    return json.loads(path.read_text(encoding='utf-8'))

def main(argv=None):
    p=config.parser(True);a=p.parse_args(argv)
    if a.check_args and a.preflight_only: p.error('choose preview or CPU admission')
    if a.target=='all' and a.checkpoint is not None: p.error('--checkpoint requires one variant')
    if a.report is not None and a.report.exists(): p.error('submission report exists')
    selected=jobs(a);tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
    folder=config.root()/'log'/config.NAME
    admission=folder/(tag+'.admission.json')
    if a.check_args:
        print(json.dumps(dict(status='PREVIEW_ONLY',variants=[j.variant for j in selected],
            checkpoints={j.variant:str(j.checkpoint) for j in selected},outputs={j.variant:str(j.output_dir) for j in selected},
            vc_args=command(a.target,admission,tag),total_gpu_jobs=1,total_simultaneous_gpus=1,protocol=config.protocol()),ensure_ascii=False))
        return 0
    config.parents();folder.mkdir(parents=True,exist_ok=True)
    path=a.report or folder/(tag+'.submission.json')
    report=dict(status='RUNNING',cpu={},vc_attempted=False);accepted=[];shared=None
    for job in selected:
        try: item=admit(job,folder/(tag+'.'+job.variant+'.cpu.json'))
        except Exception as exc: item=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
        report['cpu'][job.variant]=item
        if item.get('status')=='READY_FOR_GPU':
            bindings=item['bindings'];current=(bindings['catalog'],bindings['prompts'],bindings['rotations'])
            if shared is not None and current!=shared: item.update(status='FAILED',error='cross-variant catalog/prompt differs')
            else:
                shared=current
                for k,v in bindings.items(): setattr(job,'expected_'+k+'_sha256',v)
                accepted.append(dict(variant=job.variant,argv=config.forwarded(job),bindings=bindings))
        common.write_json(path,report)
    if accepted:
        document=dict(schema=1,jobs=accepted,physical_gpus=1,source_sha256=config.source_identity())
        document['seal']=config.sha(document);common.write_json(admission,document)
        if not a.preflight_only:
            args=command(a.target,admission,tag);report.update(vc_attempted=True,vc_args=args)
            try:
                result=subprocess.run(args,capture_output=True,text=True)
                report.update(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
            except Exception as exc: report.update(returncode=-1,error=repr(exc))
    okay=len(accepted)==len(selected) and (a.preflight_only or report.get('returncode')==0)
    report.update(status=('READY_FOR_GPU' if a.preflight_only else 'SUBMITTED') if okay else 'FAILED',
        admission_json=str(admission) if accepted else None,total_gpu_jobs=int(report['vc_attempted']))
    common.write_json(path,report)
    print(json.dumps(dict(status=report['status'],report=str(path),vc_attempted=report['vc_attempted'])),flush=True)
    return int(not okay)

if __name__=='__main__': raise SystemExit(main())
