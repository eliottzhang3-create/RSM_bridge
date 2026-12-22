"""One task per3090, durable row commits, shared CPU frontends, no training."""
import argparse
import json
import platform
import time
import traceback
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.frontend import bind_gpu_environment,gpu,model_digest,tensor_sha
from . import config,data,storage

def run(a,gpu_audit,device='cuda:0'):
 import torch
 from . import preflight,frontend,engine
 instance,rows,descriptions,plan,admitted=preflight.admission(a,device=device)
 front=frontend.Frontend(instance,a.output_root);e=engine.Engine(instance,a.variant)
 identity=json.loads(json.dumps(dict(schema=1,task=a.task,model_spec=config.MODELS[a.variant],bindings=admitted['bindings'],protocol=config.protocol(),
  execution=dict(torch=str(torch.__version__),transformers=__import__('transformers').__version__,python=platform.python_version(),
   lm_device=device,frontend_device='cpu',threads=torch.get_num_threads(),gpu_name=gpu_audit['name'],torch_cuda=torch.version.cuda))))
 directory=a.output_dir;started=time.monotonic()
 with storage.output_lock(directory):
  storage.claim_output(directory,identity)
  for name,value in [('input_catalog.json',rows),('prompts.json',descriptions),('audio_plan.json',plan)]:storage.immutable_json(directory/name,value)
  common.write_json(directory/'model_audit.json',admitted);journal=storage.Journal(directory,rows,a.task);report_path=directory/'analysis_report.json'
  if report_path.exists() and json.loads(report_path.read_text(encoding='utf-8')).get('status')=='PASS':
   storage.complete(directory,a.task);print(json.dumps(dict(status='PASS_REUSED',task=a.task)),flush=True);return
  report=dict(status='RUNNING',task=a.task,identity_sha256=config.sha(identity),rows_completed=len(journal.rows),gpu=gpu_audit,
   expected_decisions=sum(len(config.inventory(a.task,r)) for r in rows),large_traces_returned=False,prefix_cache_returned=False)
  common.write_json(report_path,report);before=model_digest(instance.model);verified={}
  def projected(index,silence=False):
   meta=plan[index];path=(a.audio_root/meta['audio_relative']).resolve()
   if not path.is_relative_to(a.audio_root.resolve()):raise ValueError('audio escaped root')
   stat=path.stat();stamp=(stat.st_size,stat.st_mtime_ns)
   if index not in verified:
    if stat.st_size!=meta['encoded_bytes'] or config.file_sha(path)!=meta['encoded_sha256']:raise ValueError('audio changed since plan')
    verified[index]=stamp
   elif verified[index]!=stamp:raise ValueError('audio changed during task')
   value,audit=front.audio(path,meta,silence)
   after=path.stat()
   if (after.st_size,after.st_mtime_ns)!=stamp:raise ValueError('audio changed during encoding/cache use')
   return value,dict(audit,audio_relative=meta['audio_relative'],encoded_sha256=meta['encoded_sha256'],source_fold=meta['source_fold'],valid_samples=meta['valid_samples'])
  try:
   first=len(journal.rows)
   for i in range(first,len(rows)):
    row,d=rows[i],descriptions[i];verify=i<3 or i==len(rows)-1 or i==first
    correct,ca=projected(i);provenance=dict(correct=ca);decisions={};audit={};arrays={}
    if a.panel in ('joint','sep'):
     silence,sa=projected(i,True);j=plan[i]['donor_row'];donor,da=projected(j)
     if {k:v for k,v in ca['features'].items() if 'mask' in k}!={k:v for k,v in sa['features'].items() if 'mask' in k}:raise ValueError('silence mask differs from recipient')
     provenance.update(silence=sa,donor=dict(da,donor_row=j,donor_id=rows[j]['id'],duration_relative_error=plan[i]['duration_relative_error']))
    if a.panel=='joint':
     views={}
     for shift,order,view in data.rotations(row):
      rd=d if shift==0 else data.describe(instance,view)
      for name,value in [('correct',correct),('silence',silence),('donor',donor)]:
       p,m=front.prefix(value,rd);result,validation=e.simple(p,m,view,rd,order,verify and shift==0)
       decisions.update({f'{name}/r{shift:02d}/'+k:v for k,v in result.items()})
       views[f'{name}/r{shift:02d}']=dict(prefix_sha256=tensor_sha(p),prompt_sha256=config.sha(rd),validation=validation)
     audit=dict(validation=views['correct/r00']['validation'],views=views)
    else:
     p,m=front.prefix(correct,d);silent_state=other_state=None
     if a.panel=='sep':
      sp,sm=front.prefix(silence,d);op,om=front.prefix(donor,d)
      silent_state=e.snapshot(sp,sm);other_state=e.snapshot(op,om)
     decisions,audit,arrays=e.panel(a.task,p,m,row,d,silent_state,other_state,verify)
     audit['prefix_sha256']=tensor_sha(p)
    item=dict(row_index=i,id=row['id'],sample_sha256=config.sha(row),decisions=decisions,audit=audit,input_provenance=provenance)
    if arrays:item['sep_vectors']=storage.save_arrays(directory,f'sep_vectors/row_{i:05d}.npz',arrays)
    journal.append(item);report.update(rows_completed=i+1,seconds=time.monotonic()-started);common.write_json(report_path,report)
    print(json.dumps(dict(task=a.task,rows=i+1,total=len(rows),seconds=report['seconds'])),flush=True)
    del item,decisions,audit,arrays,p,m
   if model_digest(instance.model)!=before:raise ValueError('parameters or buffers changed')
   if config.source_identity()!=admitted['bindings']['source'] or config.file_sha(a.metadata_json)!=admitted['dataset_audit']['metadata_sha256']:raise ValueError('source/metadata changed')
   for index in verified:
    if config.file_sha(a.audio_root/plan[index]['audio_relative'])!=plan[index]['encoded_sha256']:raise ValueError('audio changed by end of task')
   checks=[r['audit']['validation']['native_full'] for r in journal.rows if 'native_full' in r['audit']['validation']]
   controls=[v for r in journal.rows for v in r['audit']['validation'].get('controls',{}).values()]
   report.update(status='PASS',rows_completed=len(rows),model_state_unchanged=True,questions_sha256=config.file_sha(journal.path),
    decisions_completed=sum(len(r['decisions']) for r in journal.rows),seconds=time.monotonic()-started,native_checks=len(checks),
    native_argmax_mismatches=sum(not r['argmax_equal'] for r in checks),control_argmax_mismatches=sum(not r['argmax_equal'] for r in controls),
    numerical_review_required=any(not r['argmax_equal'] for r in checks+controls),
    max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if str(device).startswith('cuda') else None)
   common.write_json(report_path,report);storage.complete(directory,a.task)
  except BaseException as exc:
   report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started);common.write_json(report_path,report);raise

def main(argv=None):
 bind_gpu_environment();common.offline()
 import torch
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 p=argparse.ArgumentParser(__doc__);p.add_argument('--admission-json',type=Path,required=True);a=p.parse_args(argv)
 doc=json.loads(a.admission_json.read_text(encoding='utf-8'))
 if doc.get('seal')!=config.sha({k:v for k,v in doc.items() if k!='seal'}) or doc.get('source_sha256')!=config.source_identity() or doc.get('physical_gpus')!=1:raise ValueError('sealed admission changed')
 job=config.resolve(config.parser().parse_args(doc['argv']))
 if job.task!=doc['task'] or any(getattr(job,'expected_'+k+'_sha256')!=v for k,v in doc['bindings'].items()):raise ValueError('task bindings differ')
 run(job,gpu());return 0
if __name__=='__main__':raise SystemExit(main())
