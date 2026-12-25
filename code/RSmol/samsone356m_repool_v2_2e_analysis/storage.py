"""Durable row transactions, scientific completeness and remote-only state cache."""
from pathlib import Path
from samsone_stage1 import common
from samsone_eval.storage import recover,append_line,output_lock
from samsone356m_mesh_second_loop.storage import validate_decision
from . import config,util

FILES=('run_config.json','input_catalog.json','views.json','plan.json','model_audit.json','analysis_report.json','questions.jsonl','progress.jsonl')

def validate(item,row,task,plan,directory=None):
 if item.get('row_index')!=row['row_index']or item.get('id')!=row['id']or item.get('sample_sha256')!=common.sha(row)or item.get('record_sha256')!=common.sha({k:v for k,v in item.items()if k!='record_sha256'}):raise ValueError('row identity/checksum')
 if set(item['decisions'])!=set(config.inventory(task,row,plan)):raise ValueError('incomplete condition inventory')
 for name,d in item['decisions'].items():
  shift=int(name.split('/')[0][1:]);k=len(row['choices']);order=list(range(shift,k))+list(range(shift));validate_decision(d,row,order)
  if d['content_aligned_logits']!=[d['candidate_logits'][order.index(i)]for i in range(k)]:raise ValueError('content logit alignment')
  tr=d.get('trajectory',{})
  if tr.get('final_norm_calls')!=1 or tr.get('cache_slots')!=0 or not tr.get('full_sequence'):raise ValueError('Coda/FinalNorm/noCache contract')
 variant,benchmark,panel=config.TASKS[task];shifts=[0]if panel=='restore'else range(len(row['choices']))
 if set(item.get('views',{}))!={f'r{s:02d}'for s in shifts}:raise ValueError('missing view input/audit')
 for s in shifts:
  view=item['views'][f'r{s:02d}'];k=len(row['choices'])
  if view.get('order')!=list(range(s,k))+list(range(s))or not view.get('prefix_sha256')or not view.get('description_sha256'):raise ValueError('view provenance changed')
  if panel in ('main','longitudinal'):
   first=view.get('audit',{}).get('first_trace',{})
   if first.get('layer_trace')!=list(range(28))or first.get('router_trace')!=list(config.ROUTERS)or first.get('final_norm_calls')!=0:raise ValueError('first pass execution trace')
 if panel in ('main','longitudinal')and len(item.get('artifacts',[]))!=1:raise ValueError('original router/branch compact artifact missing')
 if panel in ('restore','reference')and item.get('artifacts'):raise ValueError('unexpected restore/reference transfer array')
 if directory is not None:
  for artifact in item.get('artifacts',[]):
   if artifact['relative']!=f"compact/row_{row['row_index']:04d}.npz":raise ValueError('unexpected transfer artifact path')
   values=util.load_arrays(Path(directory)/artifact['relative'],artifact)
   import numpy as np
   if set(values)!={'router_probabilities','window_gate','weights','injection_norm','valid_counts'}:raise ValueError('compact artifact inventory')
   router=values['router_probabilities']
   if router.ndim!=3 or router.shape[0]!=6 or router.shape[-1]!=5 or (router<0).any()or not np.allclose(router.sum(-1),1,atol=2e-6,rtol=2e-6):raise ValueError('router probability array')
   if values['weights'].shape!=(1,4,50,30)or values['window_gate'].shape!=(1,50)or values['valid_counts'].shape!=(1,50):raise ValueError('branch compact array shape')

class Journal:
 def __init__(self,directory,rows,plan,task):
  self.directory=Path(directory);self.path=self.directory/'questions.jsonl';self.progress=self.directory/'progress.jsonl';self.catalog=rows;self.plan=plan;self.task=task
  self.rows=recover(self.path)
  if len(self.rows)>len(rows):raise ValueError('too many journal rows')
  for item,row in zip(self.rows,rows):validate(item,row,task,plan[row['row_index']],self.directory)
  events=recover(self.progress);wanted=[self.event(x)for x in self.rows]
  if len(events)>len(wanted)or events!=wanted[:len(events)]:raise ValueError('progress changed')
  for event in wanted[len(events):]:append_line(self.progress,event)
 @staticmethod
 def event(x):return dict(row_index=x['row_index'],record_sha256=x['record_sha256'])
 def append(self,item):
  row=self.catalog[len(self.rows)];item=util.clean(item);item['record_sha256']=common.sha(item);validate(item,row,self.task,self.plan[row['row_index']],self.directory);append_line(self.path,item);self.rows.append(item);append_line(self.progress,self.event(item))

def complete(directory,task):
 directory=Path(directory);cfg=util.read(directory/'run_config.json');report=util.read(directory/'analysis_report.json');rows=util.read(directory/'input_catalog.json');views=util.read(directory/'views.json');plan=util.read(directory/'plan.json')
 variant,benchmark,panel=config.TASKS[task]
 if cfg['task']!=task or cfg['spec']!=util.clean(config.task_spec(task))or cfg['protocol']!=util.clean(config.protocol())or cfg['binding_hash']!=common.sha(cfg['bindings']):raise ValueError('changed task/model/protocol binding')
 if cfg['bindings']['catalog']!=common.sha(rows)or cfg['bindings']['views']!=common.sha(views)or cfg['bindings']['plan']!=common.sha(plan):raise ValueError('input bindings changed')
 selected=[r for r in rows if plan['rows'][r['row_index']]['restore_selected']]if panel=='restore'else rows
 expected=300 if panel=='restore'else 1000
 if len(rows)!=1000 or len(selected)!=expected or report['status']!='PASS'or report.get('smoke_only')or report.get('rows_completed')!=expected or report.get('identity_sha256')!=common.sha(cfg)or not report.get('model_state_unchanged')or not report.get('source_unchanged'):raise ValueError('incomplete output: status/coverage/identity changed')
 if common.file_sha(directory/'questions.jsonl')!=report['questions_sha256']:raise ValueError('questions checksum changed')
 journal=Journal(directory,selected,plan['rows'],task)
 if len(journal.rows)!=expected:raise ValueError('incomplete journal')
 audit=util.read(directory/'model_audit.json')
 if audit['bindings']!=cfg['bindings']or audit['binding_hash']!=cfg['binding_hash']:raise ValueError('model admission binding differs')
 for index in (0,1,2,expected-1):
  if 'native_full'not in journal.rows[index]['views']['r00']['audit']['validation']:raise ValueError('required native reference anchor missing')
 if sum(len(q['decisions'])for q in journal.rows)!=report['decisions_completed']:raise ValueError('decision count')
 if not report.get('native_checks',0):raise ValueError('native verification missing')
 return cfg,report,journal.rows

def save_state(directory,row,arrays,binding,prefix_sha,description):
 path=Path(directory)/'_state_cache'/f'row_{row:04d}.npz';artifact=util.save_arrays(path,arrays)
 receipt=dict(binding_hash=binding,row_index=row,prefix_sha256=prefix_sha,description_sha256=common.sha(description),artifact=artifact)
 util.write(path.with_suffix('.json'),receipt);return receipt

def load_state(directory,row,receipt,binding,prefix_sha,description,device):
 import torch
 path=Path(directory)/'_state_cache'/f'row_{row:04d}.npz'
 if util.read(path.with_suffix('.json'))!=receipt or receipt['binding_hash']!=binding or receipt['row_index']!=row or receipt['prefix_sha256']!=prefix_sha or receipt['description_sha256']!=common.sha(description):raise ValueError('remote state cache identity changed')
 values=util.load_arrays(path,receipt['artifact']);expected={'m1','x2','u1','w1','rf','early',*[f'{side}_L{l}'for side in ('Full','Off')for l in config.LAYERS]}
 if set(values)!=expected:raise ValueError('remote state cache inventory')
 return {k:torch.from_numpy(v).to(device)for k,v in values.items()}
