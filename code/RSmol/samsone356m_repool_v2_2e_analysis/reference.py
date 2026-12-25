"""Read-only legacy495 verification; CPU import or missing-view GPU continuation."""
import copy,json,platform,time,traceback
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_mmar_analysis.frontend import tensor_sha,model_digest
from samsone356m_mesh_second_loop.storage import validate_decision
from . import config,data,util,storage,preflight

def load_legacy(directory,checkpoint_sha,benchmark):
 """Validate the exact scientific payload; unrelated router arrays are not imported."""
 directory=Path(directory);cfg=util.read(directory/'run_config.json');report=util.read(directory/'analysis_report.json');cat=util.read(directory/'input_catalog.json')
 expected=config.registration('mesh');spec=cfg.get('model_spec',{})
 for key in ('package','route','run','schema','stage','slots','loops','schedule','routers'):
  if util.clean(spec.get(key))!=util.clean(expected[key]):raise ValueError('legacy495 model differs: '+key)
 expected_task='mesh_correct'if benchmark=='mmau'else'r2_permute_correct'
 protocol=cfg.get('protocol',{})
 if any(protocol.get(k)!=v for k,v in dict(dtype='float32',batch_size=1,amp=False,tf32=False,use_cache=False).items())or not all(s in protocol.get('exits','')for s in ('Read(M1,Rf(X2))','Read(M2,Rf(X2))')):raise ValueError('legacy precision/exit protocol differs')
 if report.get('numerical_review_required'):raise ValueError('legacy native comparison requires review')
 if cfg['task']!=expected_task or report['status']!='PASS'or report['rows_completed']!=1000 or report.get('smoke_only',False)or not report.get('model_state_unchanged')or report['identity_sha256']!=common.sha(cfg):raise ValueError('legacy completion identity')
 if cfg['bindings']['checkpoint']!=checkpoint_sha or cfg['bindings']['catalog']!=common.sha(cat):raise ValueError('legacy checkpoint/catalog differs')
 if common.file_sha(directory/'questions.jsonl')!=report['questions_sha256']:raise ValueError('legacy journal checksum')
 rows={};count=0;wanted=('Early','Full')if benchmark=='mmau'else('E1','E2')
 with(directory/'questions.jsonl').open(encoding='utf-8')as stream:
  for i,line in enumerate(stream):
   q=json.loads(line)
   if i>=len(cat)or q.get('record_sha256')!=common.sha({k:v for k,v in q.items()if k!='record_sha256'})or q['id']!=cat[i]['id']or q['row_index']!=i or q['sample_sha256']!=common.sha(cat[i]):raise ValueError('legacy durable row changed')
   count+=len(q['decisions']);out={}
   for shift in range(len(cat[i]['choices'])):
    order=list(range(shift,len(cat[i]['choices'])))+list(range(shift))
    for old,new in zip(wanted,('Early','Full')):
     dd=q['decisions'][f'r{shift:02d}/'+old];validate_decision(dd,cat[i],order)
     tr=dd['trajectory'];logical=tr.get('logical_blocks',tr.get('logical_exit_blocks'))
     if tr.get('final_norm_calls')!=1 or tr.get('cache_slots')!=0 or not tr.get('full_sequence')or logical!=(32 if new=='Early'else 47):raise ValueError('legacy exit definition differs')
     dd=copy.deepcopy(dd);dd['trajectory']=dict(branch_layers=[28,29,30,31],logical_blocks=logical,kind=new,final_norm_calls=1,full_sequence=True,cache_slots=0);out[f'r{shift:02d}/'+new]=dd
   views={name:{k:v for k,v in value.items()if k!='audit'}|{'audit':{'validation':value.get('audit',{}).get('validation',{})}}for name,value in q['views'].items()}
   rows[i]=dict(row=q['row_index'],id=q['id'],catalog=cat[i],views=views,decisions=out,provenance=q['input_provenance'],record_sha256=q['record_sha256'])
 if len(rows)!=1000 or count!=report['decisions_completed']:raise ValueError('legacy decision coverage')
 return rows,dict(directory=str(directory),config_sha256=common.sha(cfg),questions_sha256=report['questions_sha256'],checkpoint_sha256=checkpoint_sha,record_count=1000)

def compatible(saved,row,d,prefix_sha,provenance,shift):
 if saved is None:return False,'no legacy row'
 if any(saved['catalog'].get(k)!=row.get(k)for k in ('id','question','choices','answer','prompt','gold_slot')):return False,'question/candidate content differs'
 view=saved['views'].get(f'r{shift:02d}',{})
 if view.get('prefix_sha256')!=prefix_sha or view.get('description_sha256')!=common.sha(d):return False,'native prefix/BPE differs'
 p=saved['provenance']
 comparisons=(('processed_waveform','waveform'),('processed_mask','mask'),('features','features'),('valid_samples','valid_samples'),('projected_sha256','projected_sha'),('encoder_sha256','encoder_sha'),('projector_sha256','projector_sha'))
 for old,new in comparisons:
  if old not in p or new not in provenance or p[old]!=provenance[new]:return False,'frontend identity differs: '+old
 if p.get('silence')is not False:return False,'legacy audio is not correct'
 return True,'exact model/audio/BPE/prefix'

def default_legacy(a):
 if a.legacy_results_dir:return a.legacy_results_dir
 family='samsone356m_mmau_internal_analysis'if a.benchmark=='mmau'else'samsone356m_mesh_loop_depth'
 cfg=__import__(family+'.config',fromlist=['NAMESPACE'])
 task='mesh_correct'if a.benchmark=='mmau'else'r2_permute_correct'
 namespaces=[cfg.NAMESPACE]
 if a.benchmark=='mmau':namespaces.append('samsone356m_mmau_internal_analysis_step4264_fp32_v1')
 candidates=[common.REMOTE/'outputs/RSmol'/ns/task/config.registration('mesh')['run']/'step-4264'for ns in namespaces]
 return next((p for p in candidates if(p/'analysis_report.json').is_file()),candidates[0])

def run(a,hardware,device='cpu'):
 import torch
 from .frontend import Frontend
 from samsone356m_internal_common.engine import Engine,CORE,CODA,record
 instance,rows,views,plan,admitted=preflight.admission(a,device);fe=Frontend(instance,a,plan['rows']);e=Engine(instance)
 legacy={};receipt={};legacy_path=default_legacy(a)
 if legacy_path.is_dir():legacy,receipt=load_legacy(legacy_path,admitted['bindings']['checkpoint'],a.benchmark)
 selected=rows if not a.smoke_rows else[r for r in rows if plan['rows'][r['row_index']]['restore_selected']][:a.smoke_rows]
 identity=util.clean(dict(schema=2,task=a.task,spec=config.task_spec(a.task),protocol=config.protocol(),bindings=admitted['bindings'],binding_hash=admitted['binding_hash'],
  legacy_source=receipt,execution=dict(torch=str(torch.__version__),transformers=__import__('transformers').__version__,python=platform.python_version(),threads=torch.get_num_threads(),smoke_rows=a.smoke_rows,frontend='cpu')))
 # CPU import and GPU completion share a single identity; device is recorded per operation.
 started=time.monotonic();directory=a.output_dir;reused=0;computed=0
 with storage.output_lock(directory):
  for name,value in [('run_config.json',identity),('input_catalog.json',rows),('views.json',views),('plan.json',plan)]:util.immutable(directory/name,value)
  util.write(directory/'model_audit.json',admitted);journal=storage.Journal(directory,selected,plan['rows'],a.task);reportpath=directory/'analysis_report.json'
  if reportpath.exists()and util.read(reportpath).get('status')in ('PASS','SMOKE_PASS'):
   if not a.smoke_rows:storage.complete(directory,a.task)
   print(json.dumps(dict(status='COMPLETE_REUSED',task=a.task)));return 0
  report=dict(status='RUNNING',task=a.task,identity_sha256=common.sha(identity),rows_completed=len(journal.rows),smoke_only=bool(a.smoke_rows),gpu=hardware,
   full_hidden_states_returned=False,prefix_cache_returned=False,legacy_source=receipt,operation_device=device)
  before=model_digest(instance.model)
  try:
   for position in range(len(journal.rows),len(selected)):
    row=selected[position];i=row['row_index'];projected,context,provenance=fe.encode_row(row);decisions={};va={};reuseproof={}
    for shift,order,viewrow in data.rotations(row):
     d=views[i][shift]['description'];prefix,mask=fe.prefix(projected,d);psha=tensor_sha(prefix)
     ok,reason=compatible(legacy.get(i),row,d,psha,provenance,shift);validation={}
     if ok:
      saved=legacy[i];validation=copy.deepcopy(saved['views'][f'r{shift:02d}']['audit']['validation'])
      if position in (0,1,2,len(selected)-1)and shift==0 and'native_full'not in validation:ok=False;reason='legacy native anchor missing'
     if ok:
      for name in ('Early','Full'):decisions[f'r{shift:02d}/'+name]=copy.deepcopy(saved['decisions'][f'r{shift:02d}/'+name])
      reused+=2;reuseproof[f'r{shift:02d}']=dict(record_sha256=saved['record_sha256'],reason=reason)
     else:
      if device=='cpu':
       report.update(status='NEEDS_GPU',pending_row=i,pending_view=shift,reason=reason,rows_completed=len(journal.rows),seconds=time.monotonic()-started)
       util.write(reportpath,report);print(json.dumps(dict(status='NEEDS_GPU',task=a.task,row=i,view=shift,reason=reason)));return 2
      with e.observed(),torch.inference_mode():
       e.prepare(prefix,mask);state=e.first(prefix);early=e.coda(state['early']);u2=e.blocks(state['x2'],CORE);full=e.coda(e.read(e.write(state['m1'],u2,state['w1']),state['rf'])*e.valid)
       for name,z in [('Early',early),('Full',full)]:decisions[f'r{shift:02d}/'+name]=record(z,viewrow,d,order,name,CODA,32 if name=='Early'else 47)
       if shift==0 and position in (0,1,2,len(selected)-1):validation['native_full']=e.reference_check(full,prefix,mask,d['candidate_ids'])
      computed+=2
     va[f'r{shift:02d}']=dict(prefix_sha256=psha,description_sha256=common.sha(d),order=order,audit=dict(validation=validation))
    journal.append(dict(row_index=i,id=row['id'],sample_sha256=common.sha(row),decisions=decisions,views=va,artifacts=[],input_provenance=provenance,legacy_reuse=reuseproof))
    report.update(rows_completed=len(journal.rows),reused_decisions_this_operation=reused,computed_decisions_this_operation=computed,seconds=time.monotonic()-started);util.write(reportpath,report)
   if model_digest(instance.model)!=before:raise ValueError('reference model changed')
   if config.source_identity()!=admitted['bindings']['source']:raise ValueError('source changed')
   for row,meta in zip(rows,plan['rows']):
    if common.file_sha(data.audio_path(a,row))!=meta['encoded_sha256']:raise ValueError('reference audio changed at completion')
   checks=[v['audit']['validation']['native_full']for q in journal.rows for v in q['views'].values()if'native_full'in v['audit']['validation']]
   report.update(status='SMOKE_PASS'if a.smoke_rows else'PASS',model_state_unchanged=True,source_unchanged=True,questions_sha256=common.file_sha(journal.path),decisions_completed=sum(len(q['decisions'])for q in journal.rows),native_checks=len(checks),numerical_review_required=any(x.get('candidate_argmax_equal')is False for x in checks),seconds=time.monotonic()-started)
   util.write(reportpath,report)
   if not a.smoke_rows:storage.complete(directory,a.task)
   print(json.dumps(dict(status=report['status'],task=a.task,reused=reused,computed=computed)));return 0
  except BaseException as exc:
   report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),seconds=time.monotonic()-started);util.write(reportpath,report);raise

def main(argv=None):
 a=config.resolve(config.parser().parse_args(argv));common.offline()
 if a.panel!='reference':raise ValueError('CPU import requires a mesh reference task')
 if a.check_args:print(json.dumps(dict(task=a.task,legacy=str(default_legacy(a)),checkpoint=str(a.checkpoint))));return 0
 return run(a,dict(name='CPU import; zero GPU submissions'),'cpu')

if __name__=='__main__':raise SystemExit(main())
