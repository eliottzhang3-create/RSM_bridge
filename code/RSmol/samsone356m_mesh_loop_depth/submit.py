"""Three sequential model admissions, then nine independent single3090 jobs."""
import copy
from datetime import datetime
import json
import os
import shlex
import subprocess
import sys
import traceback
from samsone_stage1 import common
from . import config,reference

def jobs(a):
 selected=[t for t,(v,p) in config.TASKS.items() if a.target=='all' or a.target==t or a.target==v]
 result=[]
 for task in selected:
  j=copy.copy(a);j.task=task;result.append(config.resolve(j))
 return result
def command(task,admission,tag):
 name='meshdepth-'+task+'-'+config.sha((task,tag))[:10]
 return ['vc','submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1',
  '-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(config.root()),'JOB=1:1',str(config.root()/'log'/config.NAME/(name+'.JOB.log')),
  '--cmd',shlex.join(['bash',config.NAME+'/run.sh','worker','--admission-json',str(admission)])]
def admit(job,path):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 r=subprocess.run([sys.executable,'-B','-m',config.NAME+'.preflight',*config.forwarded(job),'--report',str(path)],env=env,capture_output=True,text=True)
 if r.returncode or not path.is_file():return dict(status='FAILED',returncode=r.returncode,stdout=r.stdout,stderr=r.stderr)
 return json.loads(path.read_text(encoding='utf-8'))
def main(argv=None):
 p=config.parser(True);a=p.parse_args(argv);selected=jobs(a)
 if a.check_args and a.preflight_only:p.error('choose preview or CPU admission')
 if a.checkpoint is not None and len({j.variant for j in selected})!=1:p.error('--checkpoint requires one model')
 if a.report and a.report.exists():p.error('submission report exists')
 tag=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid());folder=config.root()/'log'/config.NAME
 if a.check_args:
  print(json.dumps(dict(status='PREVIEW_ONLY',tasks=[j.task for j in selected],checkpoints={j.variant:str(j.checkpoint) for j in selected},
   commands={j.task:command(j.task,folder/(tag+'.'+j.task+'.admission.json'),tag) for j in selected},
   total_gpu_jobs=len(selected),gpus_per_job=1,protocol=config.protocol()),ensure_ascii=False));return 0
 config.parents();folder.mkdir(parents=True,exist_ok=True);reportpath=a.report or folder/(tag+'.submission.json')
 report=dict(status='RUNNING',cpu={},submissions={},actual_submissions=0);accepted={};shared=None;planpath=a.audio_plan_json
 # A is imported once without loading a model. Incomplete A cannot silently change the comparison set.
 try:report['reference']=reference.prepare(selected[0])
 except Exception as exc:
  report.update(status='FAILED',reference_error=repr(exc),traceback=traceback.format_exc());common.write_json(reportpath,report);print(json.dumps(dict(status='FAILED',report=str(reportpath),actual_submissions=0)));return 1
 for variant in dict.fromkeys(j.variant for j in selected):
  job=copy.copy(next(j for j in selected if j.variant==variant));job.audio_plan_json=planpath
  try:entry=admit(job,folder/(tag+'.'+variant+'.cpu.json'))
  except Exception as exc:entry=dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
  if entry.get('status')=='READY_FOR_GPU':
   if planpath is None:
    planpath=folder/(tag+'.audio_plan.json');common.write_json(planpath,entry['prepared_audio_plan'])
   b=entry['bindings'];same=tuple(b[k] for k in ('catalog','prompts','rotations','audio_plan'))
   if shared is not None and same!=shared:entry.update(status='FAILED',error='cross-model input plan/prompt mismatch')
   else:shared=same;accepted[variant]=b
  entry.pop('prepared_audio_plan',None);report['cpu'][variant]=entry;common.write_json(reportpath,report)
 seals={r.get('training_dataset_seal') for r in report['cpu'].values() if r.get('status')=='READY_FOR_GPU'}
 if len(seals)>1:
  report.update(status='FAILED',error='training dataset seals differ across registered variants');common.write_json(reportpath,report);return 1
 # Each CPU subprocess has exited; no loaded CPU model survives any following vc.
 for job in selected:
  if job.variant not in accepted:
   report['submissions'][job.task]=dict(status='BLOCKED_CPU');continue
  job.audio_plan_json=planpath
  for k,v in accepted[job.variant].items():setattr(job,'expected_'+k+'_sha256',v)
  path=folder/(tag+'.'+job.task+'.admission.json');doc=dict(schema=1,task=job.task,argv=config.forwarded(job),bindings=accepted[job.variant],physical_gpus=1,source_sha256=config.source_identity())
  doc['seal']=config.sha(doc);common.write_json(path,doc)
  item=dict(status='READY_FOR_GPU',admission_json=str(path))
  if not a.preflight_only:
   args=command(job.task,path,tag);report['actual_submissions']+=1
   try:
    r=subprocess.run(args,capture_output=True,text=True);item.update(status='SUBMITTED' if r.returncode==0 else 'FAILED',returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,vc_args=args)
   except Exception as exc:item.update(status='FAILED',error=repr(exc),vc_args=args)
  report['submissions'][job.task]=item;common.write_json(reportpath,report)
 expected='READY_FOR_GPU' if a.preflight_only else 'SUBMITTED';okay=all(r['status']==expected for r in report['submissions'].values())
 report['status']=expected if okay else 'FAILED';common.write_json(reportpath,report)
 print(json.dumps(dict(status=report['status'],report=str(reportpath),actual_submissions=report['actual_submissions'])),flush=True);return int(not okay)
if __name__=='__main__':raise SystemExit(main())
