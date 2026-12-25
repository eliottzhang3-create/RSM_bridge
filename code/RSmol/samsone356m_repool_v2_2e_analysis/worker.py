"""One allocated3090 per model/dataset/panel; target first pass reused per view."""
import argparse,importlib,json,platform,time,traceback
from pathlib import Path
from samsone_stage1 import common
from . import config,data,util,storage,preflight

def run(a,hardware,device='cuda:0'):
 if a.panel=='reference':
  from .reference import run as reference_run
  return reference_run(a,hardware,device)
 import torch
 from samsone356m_mesh_mmar_analysis.frontend import model_digest,tensor_sha
 from .frontend import Frontend
 from .engine import Engine
 instance,rows,views,plan,admitted=preflight.admission(a,device);fe=Frontend(instance,a,plan['rows']);engine=Engine(instance,a.variant)
 from . import reuse4e
 old4=reuse4e.load(a,admitted)if a.panel=='longitudinal'else None
 selected=[r for r in rows if plan['rows'][r['row_index']]['restore_selected']]if a.panel=='restore'else rows
 if a.smoke_rows:selected=[r for r in selected if plan['rows'][r['row_index']]['restore_selected']][:a.smoke_rows]
 identity=dict(schema=2,task=a.task,spec=config.task_spec(a.task),protocol=config.protocol(),bindings=admitted['bindings'],binding_hash=admitted['binding_hash'],
  execution=dict(torch=str(torch.__version__),transformers=__import__('transformers').__version__,python=platform.python_version(),threads=torch.get_num_threads(),device=device,frontend='cpu',smoke_rows=a.smoke_rows))
 identity=util.clean(identity);started=time.monotonic();directory=a.output_dir
 with storage.output_lock(directory):
  util.immutable(directory/'run_config.json',identity);util.immutable(directory/'input_catalog.json',rows);util.immutable(directory/'views.json',views);util.immutable(directory/'plan.json',plan);util.write(directory/'model_audit.json',admitted)
  journal=storage.Journal(directory,selected,plan['rows'],a.task);reportpath=directory/'analysis_report.json'
  if reportpath.exists()and util.read(reportpath).get('status')in ('PASS','SMOKE_PASS'):
   if not a.smoke_rows:storage.complete(directory,a.task)
   print(json.dumps(dict(status='COMPLETE_REUSED',task=a.task)));return
  report=dict(status='RUNNING',task=a.task,identity_sha256=common.sha(identity),rows_completed=len(journal.rows),expected_rows=len(selected),smoke_only=bool(a.smoke_rows),gpu=hardware,full_hidden_states_returned=False,prefix_cache_returned=False)
  util.write(reportpath,report);before=model_digest(instance.model);main_records=None
  try:
   if a.panel=='restore':
    if a.smoke_rows:
     cfg=util.read(a.main_dir/'run_config.json');mr=util.read(a.main_dir/'analysis_report.json')
     if mr['status']!='SMOKE_PASS'or cfg['execution']['smoke_rows']!=a.smoke_rows:raise ValueError('matching main smoke required')
     expected=[r for r in rows if plan['rows'][r['row_index']]['restore_selected']][:a.smoke_rows]
     main_records=storage.Journal(a.main_dir,expected,plan['rows'],f'{a.variant}_{a.benchmark}_main').rows
    else:cfg,_,main_records=storage.complete(a.main_dir,f'{a.variant}_{a.benchmark}_main')
    main_records={r['row_index']:r for r in main_records}
    if cfg['binding_hash']!=admitted['binding_hash']:raise ValueError('main/restore binding differs')
   def input_row(i,desc):
    projected,ctx,provenance=fe.encode_row(rows[i]);prefix,mask=fe.prefix(projected,desc);return prefix,mask,ctx,provenance
   first=len(journal.rows)
   for position in range(first,len(selected)):
    row=selected[position];i=row['row_index'];m=plan['rows'][i];decisions={};va={};artifacts=[];receipt=None
    verify=position in (0,1,2,len(selected)-1,first)
    if a.panel in ('main','longitudinal'):
     _,donor_context,donor_audit=fe.encode_row(rows[m['donor_row']]);provenance=None
     for shift,order,view in data.rotations(row):
      saved=views[i][shift];d=saved['description'];q=saved['query'];prefix,mask,context,pa=input_row(i,d);provenance=pa
      qp=None
      if a.panel=='main'and m['query_donor_row']is not None:
       j=m['query_donor_row'];donor_view=views[j][shift];# Same target audio, donor TEXT only.
       projected,_,_=fe.encode_row(row);p2,m2=fe.prefix(projected,donor_view['description']);qp=(p2,m2,donor_view['description'],donor_view['query'])
      imported=reuse4e.take(old4,i,row,d,tensor_sha(prefix),pa,donor_audit,shift,engine.module,instance.model.projector,{k:v.to(device)for k,v in context.items()})if old4 is not None else None
      if imported is None:result,audit,arrays,cache=engine.collect(prefix,mask,view,d,q,context,donor_context,qp,order,shift,verify and shift==0,panel=a.panel)
      else:result,audit,arrays,cache=imported
      decisions.update({f'r{shift:02d}/'+k:v for k,v in result.items()});va[f'r{shift:02d}']=dict(prefix_sha256=tensor_sha(prefix),description_sha256=common.sha(d),query_sha256=common.sha(q),order=order,audit=audit)
      if arrays:
       relative=f'compact/row_{i:04d}.npz';artifact=util.save_arrays(directory/relative,arrays);artifact['relative']=relative;artifacts.append(artifact)
      if a.panel=='main'and shift==0 and m['restore_selected']:
       receipt=storage.save_state(directory,i,cache,admitted['binding_hash'],tensor_sha(prefix),d)
      del result,audit,arrays,cache,prefix,mask,context,qp
     extra=dict(donor_frontend=donor_audit,donor_row=m['donor_row'],query_donor_row=m['query_donor_row'],query_donor_eligibility=m['query_eligibility'])
    else:
     saved=views[i][0];d=saved['description'];q=saved['query'];prefix,mask,context,provenance=input_row(i,d);old=main_records[i];receipt=old.get('remote_state_cache')
     if receipt is None:raise FileNotFoundError('selected main state cache missing; retain remote _state_cache')
     arrays=storage.load_state(a.main_dir,i,receipt,admitted['binding_hash'],tensor_sha(prefix),d,device)
     result,audit=engine.restore(prefix,mask,row,d,arrays,context,q,verify)
     decisions={'r00/'+k:v for k,v in result.items()};va['r00']=dict(prefix_sha256=tensor_sha(prefix),description_sha256=common.sha(d),order=list(range(len(row['choices']))),audit=audit);extra=dict(main_record_sha256=old['record_sha256'])
     # Recovered clean endpoints must be bound to the exact main decisions.
     audit['validation']['main_endpoint_parity']={c:dict(max_abs=max(abs(x-y)for x,y in zip(result[c]['candidate_logits'],old['decisions']['r00/'+c]['candidate_logits'])),candidate_argmax_equal=result[c]['predicted_slot']==old['decisions']['r00/'+c]['predicted_slot'])for c in ('Full','RePool-Off')}
     del arrays,prefix,mask,context
    item=dict(row_index=i,id=row['id'],sample_sha256=common.sha(row),decisions=decisions,views=va,input_provenance=provenance,artifacts=artifacts,**extra)
    if a.panel=='main'and receipt is not None:item['remote_state_cache']=receipt
    journal.append(item);report.update(rows_completed=len(journal.rows),seconds=time.monotonic()-started);util.write(reportpath,report)
    print(json.dumps(dict(event='PROGRESS',task=a.task,rows_completed=len(journal.rows),expected=len(selected),row=i,seconds=report['seconds'])),flush=True)
   if model_digest(instance.model)!=before:raise ValueError('model state changed')
   if config.source_identity()!=admitted['bindings']['source']:raise ValueError('source changed during task')
   # Verify original encoded inputs still match their sealed identities.
   for r,m in zip(rows,plan['rows']):
    if common.file_sha(data.audio_path(a,r))!=m['encoded_sha256']:raise ValueError('input changed at task completion')
   checks=[view['audit']['validation']['native_full']for record in journal.rows for view in record['views'].values()if'native_full'in view['audit']['validation']]
   def mismatch(tree):
    if isinstance(tree,dict):return any((k.endswith('argmax_equal')and v is False)or mismatch(v)for k,v in tree.items())
    if isinstance(tree,list):return any(mismatch(v)for v in tree)
    return False
   report.update(status='SMOKE_PASS'if a.smoke_rows else'PASS',model_state_unchanged=True,source_unchanged=True,questions_sha256=common.file_sha(journal.path),decisions_completed=sum(len(q['decisions'])for q in journal.rows),native_checks=len(checks),native_max_abs=max((x['max_abs']for x in checks),default=None),numerical_review_required=any(mismatch(q['views'])for q in journal.rows),seconds=time.monotonic()-started,
    max_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0)if str(device).startswith('cuda')else None)
   util.write(reportpath,report)
   if not a.smoke_rows:storage.complete(directory,a.task)
  except BaseException as exc:
   report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started);util.write(reportpath,report);raise

def main(argv=None):
 from samsone356m_mesh_mmar_analysis.frontend import bind_gpu_environment,gpu
 bind_gpu_environment();common.offline()
 import torch
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 p=argparse.ArgumentParser(__doc__);p.add_argument('--admission-json',type=Path,required=True);args=p.parse_args(argv);doc=util.read(args.admission_json)
 if doc.get('seal')!=common.sha({k:v for k,v in doc.items()if k!='seal'})or doc['source']!=config.source_identity():raise ValueError('admission seal/source changed')
 a=config.resolve(config.parser().parse_args(doc['argv']))
 if a.task!=doc['task']or a.expected_binding!=doc['binding_hash']:raise ValueError('worker task/binding')
 hardware=gpu()
 if '3090'not in hardware['name']:raise ValueError('allocated3090 required')
 try:run(a,hardware);return 0
 except Exception as exc:
  path=a.output_dir.parent/(a.output_dir.name+'.'+a.task+'.failure-'+str(time.time_ns())+'.json')
  failure=dict(status='FAILED',task=a.task,error=repr(exc),traceback=traceback.format_exc(),report=str(path));util.write(path,failure);print(json.dumps(failure),flush=True);return 1
if __name__=='__main__':raise SystemExit(main())
