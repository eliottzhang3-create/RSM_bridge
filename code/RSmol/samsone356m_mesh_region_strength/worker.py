"""One model/audio task per allocated3090, shared states and durable per-question commits."""
import argparse,json,platform,time,traceback
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.frontend import bind_gpu_environment,gpu,model_digest,tensor_sha
from . import config,data,storage
def run(a,gpu_audit,device='cuda:0'):
 import torch
 from . import preflight,frontend,engine
 instance,rows,descriptions,plan,prior,admitted=preflight.admission(a,device=device)
 front=frontend.Frontend(instance,a);e=engine.Engine(instance,a.variant)
 identity=json.loads(json.dumps(dict(schema=1,task=a.task,model_spec=config.MODELS[a.variant],bindings=admitted['bindings'],protocol=config.protocol(),
  execution=dict(torch=str(torch.__version__),transformers=__import__('transformers').__version__,python=platform.python_version(),lm_device=device,
   frontend_device='cpu',threads=torch.get_num_threads(),gpu_name=gpu_audit['name'],torch_cuda=torch.version.cuda))))
 directory=a.output_dir;started=time.monotonic()
 with storage.output_lock(directory):
  storage.claim_output(directory,identity)
  for name,value in [('input_catalog.json',rows),('prompts.json',descriptions),('audio_plan.json',plan)]:storage.immutable_json(directory/name,value)
  common.write_json(directory/'model_audit.json',admitted);journal=storage.Journal(directory,rows,a.task);path=directory/'analysis_report.json'
  if path.exists() and json.loads(path.read_text(encoding='utf-8')).get('status')=='PASS':
   storage.complete(directory,a.task);print(json.dumps(dict(status='PASS_REUSED',task=a.task)),flush=True);return
  report=dict(status='RUNNING',task=a.task,identity_sha256=config.sha(identity),rows_completed=len(journal.rows),gpu=gpu_audit,
   expected_decisions=sum(len(config.inventory(a.task,r)) for r in rows),large_traces_returned=False,prefix_cache_returned=False)
  common.write_json(path,report);before=model_digest(instance.model);verified={}
  try:
   first=len(journal.rows)
   for i in range(first,len(rows)):
    row=rows[i];index=plan[i]['donor_row'] if a.audio=='donor' else i;meta=plan[index];audio_path=(a.audio_root/meta['audio_relative']).resolve()
    if not audio_path.is_relative_to(a.audio_root.resolve()):raise ValueError('audio escaped root')
    stat=audio_path.stat();stamp=(stat.st_size,stat.st_mtime_ns)
    if index not in verified:
     if stat.st_size!=meta['encoded_bytes'] or config.file_sha(audio_path)!=meta['encoded_sha256']:raise ValueError('audio changed since plan')
     verified[index]=stamp
    elif stamp!=verified[index]:raise ValueError('audio changed during task')
    projected,paudit=front.audio(audio_path,meta,a.audio=='silence')
    after=audio_path.stat()
    if (after.st_size,after.st_mtime_ns)!=stamp:raise ValueError('audio changed during frontend')
    provenance=dict(paudit,audio_relative=meta['audio_relative'],encoded_sha256=meta['encoded_sha256'],valid_samples=meta['valid_samples'],source_fold=meta['source_fold'],
     donor_row=index if a.audio=='donor' else None,donor_id=rows[index]['id'] if a.audio=='donor' else None,duration_relative_error=plan[i]['duration_relative_error'] if a.audio=='donor' else 0)
    prior.verify_audio(i,a.audio,provenance);decisions={};views={}
    for shift,order,view in data.rotations(row):
     d=descriptions[i] if shift==0 else data.describe(instance,view);prefix,mask=front.prefix(projected,d)
     prefix_sha=tensor_sha(prefix);prior.verify_prefix(i,shift,a.audio,prefix_sha)
     result,audit=e.collect(prefix,mask,view,d,order,prior,i,shift,a.audio,(i<3 or i==len(rows)-1 or i==first) and shift==0)
     decisions.update({f'r{shift:02d}/'+k:v for k,v in result.items()});views[f'r{shift:02d}']=dict(order=order,prefix_sha256=prefix_sha,description_sha256=config.sha(d),audit=audit)
    item=dict(row_index=i,id=row['id'],sample_sha256=config.sha(row),audio=a.audio,input_provenance=provenance,views=views,decisions=decisions)
    journal.append(item);report.update(rows_completed=i+1,seconds=time.monotonic()-started);common.write_json(path,report)
    print(json.dumps(dict(task=a.task,rows=i+1,total=len(rows),seconds=report['seconds'])),flush=True)
    del item,decisions,views,prefix,mask,result,audit
   if model_digest(instance.model)!=before:raise ValueError('model state changed')
   if config.source_identity()!=admitted['bindings']['source'] or config.file_sha(a.metadata_json)!=admitted['dataset_audit']['metadata_sha256']:raise ValueError('source/metadata changed')
   for index in verified:
    if config.file_sha(a.audio_root/plan[index]['audio_relative'])!=plan[index]['encoded_sha256']:raise ValueError('audio changed at end')
   native=[];checks=[];endpoints=[]
   for q in journal.rows:
    for v in q['views'].values():
     audit=v['audit'];native.extend([audit['validation']['native_full']] if 'native_full' in audit['validation'] else []);checks.extend(audit['reuse_checks'].values())
     endpoints.extend([audit['validation']['reconstructed_lambda1']] if 'reconstructed_lambda1' in audit['validation'] else [])
   total=sum(len(q['decisions']) for q in journal.rows);reuse_count=sum(d['provenance']['kind']=='reused' for q in journal.rows for d in q['decisions'].values())
   report.update(status='PASS',rows_completed=len(rows),model_state_unchanged=True,questions_sha256=config.file_sha(journal.path),decisions_completed=total,decisions_reused=reuse_count,decisions_new=total-reuse_count,
    numerical_review_required=any(not r['argmax_equal'] for r in native+endpoints) or any(not r['prediction_equal'] for r in checks),native_checks=len(native),reuse_checks=len(checks),
    native_argmax_mismatches=sum(not r['argmax_equal'] for r in native),reuse_prediction_mismatches=sum(not r['prediction_equal'] for r in checks),
    max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0) if str(device).startswith('cuda') else None,seconds=time.monotonic()-started)
   common.write_json(path,report);storage.complete(directory,a.task)
  except BaseException as exc:
   report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started);common.write_json(path,report);raise
def main(argv=None):
 bind_gpu_environment();common.offline()
 import torch
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 p=argparse.ArgumentParser(__doc__);p.add_argument('--admission-json',type=Path,required=True);a=p.parse_args(argv);doc=json.loads(a.admission_json.read_text(encoding='utf-8'))
 if doc.get('seal')!=config.sha({k:v for k,v in doc.items() if k!='seal'}) or doc.get('source_sha256')!=config.source_identity() or doc.get('physical_gpus')!=1:raise ValueError('sealed admission changed')
 job=config.resolve(config.parser().parse_args(doc['argv']))
 if job.task!=doc['task'] or any(getattr(job,'expected_'+k+'_sha256')!=v for k,v in doc['bindings'].items()):raise ValueError('task bindings differ')
 run(job,gpu());return 0
if __name__=='__main__':raise SystemExit(main())
