"""Strict independent metric, trajectory and durable identity validation (stdlib only)."""
import json,math
from pathlib import Path
from samsone_eval.storage import recover,append_line,output_lock,claim_output
from samsone356m_mesh_mmar_analysis.storage import immutable_json
from samsone356m_mesh_second_loop.storage import validate_decision,logsumexp
from . import config
def finite_tree(value):
 if isinstance(value,float)and not math.isfinite(value):raise ValueError('nonfinite serialized value')
 if isinstance(value,dict):
  for v in value.values():finite_tree(v)
 elif isinstance(value,list):
  for v in value:finite_tree(v)
def validate(item,row,task):
 if item.get('row_index')!=row['row_index']or item.get('id')!=row['id']or item.get('sample_sha256')!=config.sha(row)or item.get('record_sha256')!=config.sha({k:v for k,v in item.items()if k!='record_sha256'}):raise ValueError('row/checksum identity differs')
 inventory=config.inventory(task,row);model,audio=config.TASKS[task];spec=config.MODELS[model];loops=spec['loops'];k=len(row['choices'])
 if set(item.get('decisions',{}))!=set(inventory):raise ValueError('condition coverage differs')
 for name,d in item['decisions'].items():
  meta=inventory[name];order=meta['order'];validate_decision(d,row,order)
  z=d['candidate_logits'];vocab_lse=d['vocab_logsumexp'];candidate_lse=logsumexp(z)
  if(abs(d['candidate_logsumexp']-candidate_lse)>1e-9 or abs(d['log_letter_mass']-(candidate_lse-vocab_lse))>1e-9 or abs(d['letter_mass']-math.exp(d['log_letter_mass']))>1e-10 or
   max(abs(lp-(v-vocab_lse))for lp,v in zip(d['vocab_candidate_log_probabilities'],z))>1e-9 or max(abs(p-math.exp(v-vocab_lse))for p,v in zip(d['vocab_candidate_probabilities'],z))>1e-10):raise ValueError('full vocabulary normalization differs')
  if d.get('content_aligned_logits')!=[d['candidate_logits'][order.index(j)]for j in range(k)]:raise ValueError('aligned logits differ')
  t=d.get('trajectory',{})
  if t!=dict(branch_layers=list(range(28,32)),final_norm_calls=1,full_sequence=True,cache_slots=0,logical_exit_blocks=17+15*meta['exit'],exit=meta['exit'],kind=meta['kind'])or d.get('provenance')!={'kind':'computed'}:raise ValueError('Coda/exit provenance differs')
 views=item.get('views',{})
 if set(views)!={f'r{i:02d}'for i in range(k)}:raise ValueError('all cyclic views required')
 for name,v in views.items():
  shift=int(name[1:]);expected=list(range(shift,k))+list(range(shift))
  if v.get('order')!=expected or not v.get('prefix_sha256')or not v.get('description_sha256'):raise ValueError('input view proof missing')
  audit=v['audit'];trunk=audit['normal_trunk']
  if trunk!=dict(layer_trace=[*range(13),*tuple(range(13,28))*loops],router_trace=list(spec['routers']),final_norm_calls=0,computed_once_per_input=True):raise ValueError('normal trunk differs')
  geo=audit['geometry'];expectedroutes={*spec['routers'],*('exit_E'+str(i)+'_read'for i in range(1,loops+1))}
  if set(geo['routers'])!=expectedroutes or geo['RMSNorm']['layer']!=29 or not geo['selected_positions']:raise ValueError('router/geometry inventory differs')
  for r,regions in geo['routers'].items():
   if set(regions)!=set(geo['region_positions']):raise ValueError('region coverage differs')
   for region,dg in regions.items():
    n=dg['tokens'];counts=dg['argmax_counts']
    if len(counts)!=spec['slots']or sum(counts)!=n:raise ValueError('slot utilization differs')
    if n and(len(dg['mean'])!=spec['slots']or len(dg['variance'])!=spec['slots']or abs(sum(dg['mean'])-1)>2e-6 or any(v<0 for v in dg['mean']+dg['variance'])):raise ValueError('invalid router moments')
  p1=audio=='correct'and shift==0 and model!='r3_original'
  mechanisms=audit['mechanisms'];keys={'KO_OA2','KO_AO2'}if p1 else set()
  if p1 and loops==3:keys|={'KO_OA3','KO_OA23','KO_AO3','paths'}
  if set(mechanisms)!=keys:raise ValueError('mechanism coverage differs')
  for edge,info in mechanisms.items():
   if edge=='paths':continue
   first=min(info['loops'])
   if info['mask']['blocked_edges']<=0 or len(info['recomputed'])!=loops-first+1:raise ValueError('knockout branch incomplete')
   for t,trace in enumerate(info['recomputed'],first):
    if trace!=dict(loop=t,layers=list(range(13,28)),routers=['write_'+str(t-1),'read_'+str(t-1)if t<loops else'read_final'],masked=t in info['loops']):raise ValueError('causal branch trace differs')
 if item.get('audio')!=audio or item.get('input_provenance',{}).get('silence')!=(audio=='silence'):raise ValueError('audio proof differs')
 finite_tree(item);json.dumps(item,allow_nan=False)
class Journal:
 def __init__(self,directory,rows,task):
  self.path=directory/'questions.jsonl';self.progress=directory/'progress.jsonl';self.catalog=rows;self.task=task;self.rows=recover(self.path)
  if len(self.rows)>len(rows):raise ValueError('too many rows')
  for q,r in zip(self.rows,rows):validate(q,r,task)
  events=recover(self.progress);wanted=[self.event(q)for q in self.rows]
  if events!=wanted[:len(events)]or len(events)>len(wanted):raise ValueError('progress conflicts')
  for event in wanted[len(events):]:append_line(self.progress,event)
 @staticmethod
 def event(q):return dict(row_index=q['row_index'],id=q['id'],record_sha256=q['record_sha256'])
 def append(self,item):
  if len(self.rows)>=len(self.catalog):raise ValueError('journal complete')
  item={k:v for k,v in item.items()if k!='record_sha256'};item['record_sha256']=config.sha(item);validate(item,self.catalog[len(self.rows)],self.task)
  append_line(self.path,item);self.rows.append(item);append_line(self.progress,self.event(item))
def complete(directory,task,keep_questions=True):
 directory=Path(directory);cfg=json.loads((directory/'run_config.json').read_text(encoding='utf-8'));report=json.loads((directory/'analysis_report.json').read_text(encoding='utf-8'))
 rows=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'));prompts=json.loads((directory/'prompts.json').read_text(encoding='utf-8'));plan=json.loads((directory/'audio_plan.json').read_text(encoding='utf-8'));audit=json.loads((directory/'model_audit.json').read_text(encoding='utf-8'));b=cfg['bindings']
 if(cfg.get('task')!=task or cfg.get('protocol')!=json.loads(json.dumps(config.protocol()))or cfg.get('model_spec')!=json.loads(json.dumps(config.MODELS[config.TASKS[task][0]]))or b!=audit['bindings']or b['catalog']!=config.sha(rows)or b['prompts']!=config.sha(prompts)or b['audio_plan']!=config.sha(plan)or b['audio_plan']!=config.CANONICAL_PLAN_SHA or
  report.get('status')!='PASS'or report.get('identity_sha256')!=config.sha(cfg)or report.get('questions_sha256')!=config.file_sha(directory/'questions.jsonl')or report.get('model_state_unchanged')is not True or len(rows)!=config.ROWS):raise ValueError('incomplete/changed output identity')
 qs=[];events=[];count=0
 with(directory/'questions.jsonl').open(encoding='utf-8')as stream:
  for i,row in enumerate(rows):
   line=stream.readline()
   if not line.endswith('\n'):raise ValueError('missing/partial question')
   q=json.loads(line);validate(q,row,task);events.append(Journal.event(q));count+=len(q['decisions'])
   if i<3 or i==len(rows)-1:
    if 'native_full'not in q['views']['r00']['audit']['validation']:raise ValueError('native reference missing')
   if keep_questions:qs.append(q)
  if stream.readline():raise ValueError('extra questions')
 if report.get('rows_completed')!=len(rows):raise ValueError('missing questions')
 if[json.loads(l)for l in(directory/'progress.jsonl').read_text(encoding='utf-8').splitlines()]!=events:raise ValueError('progress differs')
 if report.get('decisions_completed')!=count:raise ValueError('decision count differs')
 return cfg,rows,prompts,plan,qs,report
