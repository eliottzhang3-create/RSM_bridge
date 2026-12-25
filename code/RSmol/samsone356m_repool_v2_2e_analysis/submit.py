"""Six main jobs, then six restore jobs; all CPU processes exit before vc."""
import copy,datetime,json,os,shlex,subprocess,sys
from samsone_stage1 import common
from . import config,util,storage

def selected(a):
 jobs=[]
 for task,(variant,benchmark,panel)in config.TASKS.items():
  if a.target in ('all',task,variant,benchmark,panel):
   job=copy.copy(a);job.task=task;jobs.append(config.resolve(job))
 return jobs

def command(task,path,tag):
 name='repool-v2-'+task+'-'+common.sha(tag)[:8];log=common.ROOT/'log'/config.NAME/(name+'.JOB.log')
 return ['vc','submit','-p','pdgpu-3090','-i','docker.v2.aispeech.com/sjtu/sjtu_wumengyue-mhl:0.0.1','-c','8','-m','32G','-g','1','-n','1','-j',name,'-d',str(common.ROOT),'JOB=1:1',str(log),'--cmd',shlex.join(['bash',config.NAME+'/run.sh','worker','--admission-json',str(path)])]

def admit(job,path):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
 process=subprocess.run([sys.executable,'-B','-m',config.NAME+'.preflight',*config.forwarded(job),'--report',str(path)],env=env,capture_output=True,text=True)
 result=util.read(path)if path.exists()else dict(status='FAILED',error='CPU report missing')
 if process.returncode or result.get('status')!='READY_FOR_GPU':result.update(status='FAILED',returncode=process.returncode,stdout=process.stdout,stderr=process.stderr)
 return result

def main(argv=None):
 parser=config.parser(True);a=parser.parse_args(argv);jobs=selected(a)
 if a.check_args and a.preflight_only:parser.error('choose one preview mode')
 if a.checkpoint is not None and len({(j.variant,config.task_spec(j.task)['step'])for j in jobs})!=1:parser.error('--checkpoint requires one exact variant and step')
 if a.initial_checkpoint is not None and len({j.variant for j in jobs})!=1:parser.error('--initial-checkpoint requires one variant')
 if any(getattr(a,k)is not None for k in ('dataset_dir','metadata_json','audio_root','parquet','evaluation_script','plan_json'))and len({j.benchmark for j in jobs})!=1:parser.error('dataset path overrides require a single benchmark/task')
 folder=common.ROOT/'log'/config.NAME;tag=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+str(os.getpid())
 if a.check_args:
  print(json.dumps(dict(status='PREVIEW_ONLY',tasks=[j.task for j in jobs],gpus_per_job=1,gpu_jobs=len(jobs),main_before_restore=True,checkpoints={j.variant:str(j.checkpoint)for j in jobs},initial={j.variant:str(j.initial_checkpoint)for j in jobs},commands={j.task:command(j.task,folder/(tag+'.'+j.task+'.json'),tag)for j in jobs},protocol=config.protocol()),ensure_ascii=False));return 0
 common.offline();config.source_identity();folder.mkdir(parents=True,exist_ok=True);path=a.report or folder/(tag+'.submission.json')
 if path.exists():raise FileExistsError('submission report already exists')
 report=dict(status='RUNNING',cpu={},submissions={},actual_submissions=0);accepted={}
 # Restore dependencies must be complete before ANY jobs in this request submit.
 for job in jobs:
  if job.panel=='restore':
   try:
    if job.smoke_rows:
     cfg=util.read(job.main_dir/'run_config.json');r=util.read(job.main_dir/'analysis_report.json')
     if r['status']!='SMOKE_PASS'or cfg['execution']['smoke_rows']!=job.smoke_rows:raise ValueError('matching main smoke required')
    else:storage.complete(job.main_dir,f'{job.variant}_{job.benchmark}_main')
   except Exception as exc:
    report.update(status='FAILED',reason='Run main first; matching completed main/cache required',error=repr(exc),task=job.task);util.write(path,report);print(json.dumps(report));return 1
 for job in jobs:
  key=(job.variant,job.benchmark,config.task_spec(job.task)['step'])
  if key in accepted:continue
  p=folder/(tag+'.'+job.task+'.cpu.json');entry=admit(job,p);report['cpu'][job.task]=entry
  if entry.get('status')=='READY_FOR_GPU':accepted[key]=entry['binding_hash']
  util.write(path,report)
 if len(accepted)!=len({(j.variant,j.benchmark,config.task_spec(j.task)['step'])for j in jobs}):
  report.update(status='FAILED',reason='CPU admission failed; zero GPU submissions');util.write(path,report);print(json.dumps(dict(status='FAILED',report=str(path),actual_submissions=0)));return 1
 for job in jobs:
  job.expected_binding=accepted[job.variant,job.benchmark,config.task_spec(job.task)['step']];p=folder/(tag+'.'+job.task+'.admission.json')
  doc=dict(task=job.task,argv=config.forwarded(job),binding_hash=job.expected_binding,source=config.source_identity(),physical_gpus=1);doc['seal']=common.sha(doc);util.write(p,doc)
  item=dict(status='READY_FOR_GPU',admission=str(p))
  if not a.preflight_only:
   cmd=command(job.task,p,tag);report['actual_submissions']+=1
   try:
    result=subprocess.run(cmd,capture_output=True,text=True);item.update(status='SUBMITTED'if result.returncode==0 else'FAILED',vc_args=cmd,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
   except Exception as exc:item.update(status='FAILED',error=repr(exc),vc_args=cmd)
  report['submissions'][job.task]=item;util.write(path,report)
 wanted='READY_FOR_GPU'if a.preflight_only else'SUBMITTED';report['status']=wanted if all(r['status']==wanted for r in report['submissions'].values())else'FAILED';util.write(path,report)
 print(json.dumps(dict(status=report['status'],report=str(path),actual_submissions=report['actual_submissions'])));return int(report['status']!=wanted)
if __name__=='__main__':raise SystemExit(main())
