"""Independent metric checks, contiguous durable commits and strict resume identity."""
import json
from pathlib import Path
from samsone_eval.storage import recover,append_line,output_lock,claim_output
from samsone356m_mesh_mmar_analysis.storage import immutable_json
from samsone356m_mesh_second_loop.storage import validate_decision
from . import config
def validate(item,row,task):
 if item.get('row_index')!=row['row_index'] or item.get('id')!=row['id'] or item.get('sample_sha256')!=config.sha(row) or item.get('record_sha256')!=config.sha({k:v for k,v in item.items() if k!='record_sha256'}):raise ValueError('row/checksum identity differs')
 inventory=config.inventory(task,row);variant,audio=config.TASKS[task];stop=config.MODELS[variant]['stop']
 if set(item.get('decisions',{}))!=set(inventory):raise ValueError('condition coverage differs')
 for name,d in item['decisions'].items():
  order=inventory[name]['order'];validate_decision(d,row,order)
  if d.get('content_aligned_logits')!=[d['candidate_logits'][order.index(j)] for j in range(len(order))]:raise ValueError('aligned logits differ')
  t=d.get('trajectory',{})
  if (t.get('branch_layers')!=list(range(stop,32)) or t.get('router_trace')!=[] or t.get('final_norm_calls')!=1 or t.get('cache_slots')!=0 or t.get('full_sequence')is not True):raise ValueError('Coda trajectory differs')
  provenance=d.get('provenance',{})
  if provenance.get('kind') not in ('computed','reused'):raise ValueError('decision provenance missing')
  if provenance['kind']=='computed' and t.get('current_Coda_executed')is not True:raise ValueError('computed result has no execution')
  if provenance['kind']=='reused' and any(not provenance.get(k) for k in ('source','condition','row_record_sha256','questions_sha256','run_config_sha256','checkpoint_sha256','source_sha256')):raise ValueError('reused proof incomplete')
 views=item.get('views',{})
 if set(views)!={f'r{i:02d}' for i in range(len(row['choices']))}:raise ValueError('all orders required')
 for name,v in views.items():
  shift=int(name[1:]);expected=list(range(shift,len(row['choices'])))+list(range(shift))
  if v.get('order')!=expected or not v.get('prefix_sha256') or not v.get('description_sha256'):raise ValueError('input view proof missing')
  audit=v['audit']
  if set(audit['interventions'])!=set(config.conditions(variant))-{'full','early'} or set(audit['regions'])!=set(config.REGIONS):raise ValueError('state diagnostics incomplete')
  if audit['normal_trunk']['layer_trace']!=[*range(13),*range(13,stop),*range(13,stop)] or audit['normal_trunk']['router_trace']!=list(config.ROUTERS) or audit['normal_trunk']['final_norm_calls']!=0:raise ValueError('normal trunk mismatch')
 if item.get('audio')!=audio or not item.get('input_provenance') or item['input_provenance'].get('silence')!=(audio=='silence'):raise ValueError('audio provenance differs')
 json.dumps(item,allow_nan=False)
class Journal:
 def __init__(self,directory,rows,task):
  self.directory,self.catalog,self.task=directory,rows,task;self.path=directory/'questions.jsonl';self.progress=directory/'progress.jsonl';self.rows=recover(self.path)
  if len(self.rows)>len(rows):raise ValueError('too many rows')
  for q,r in zip(self.rows,rows):validate(q,r,task)
  events=recover(self.progress);wanted=[self.event(r) for r in self.rows]
  if events!=wanted[:len(events)] or len(events)>len(wanted):raise ValueError('progress conflicts')
  for event in wanted[len(events):]:append_line(self.progress,event)
 @staticmethod
 def event(q):return dict(row_index=q['row_index'],id=q['id'],record_sha256=q['record_sha256'])
 def append(self,item):
  if len(self.rows)>=len(self.catalog):raise ValueError('journal complete')
  item={k:v for k,v in item.items() if k!='record_sha256'};item['record_sha256']=config.sha(item)
  validate(item,self.catalog[len(self.rows)],self.task);append_line(self.path,item);self.rows.append(item);append_line(self.progress,self.event(item))
def complete(directory,task):
 directory=Path(directory);cfg=json.loads((directory/'run_config.json').read_text(encoding='utf-8'));report=json.loads((directory/'analysis_report.json').read_text(encoding='utf-8'))
 rows=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'));prompts=json.loads((directory/'prompts.json').read_text(encoding='utf-8'));plan=json.loads((directory/'audio_plan.json').read_text(encoding='utf-8'))
 model=json.loads((directory/'model_audit.json').read_text(encoding='utf-8'));raw=(directory/'questions.jsonl').read_bytes();b=cfg.get('bindings',{})
 if (cfg.get('task')!=task or cfg.get('protocol')!=json.loads(json.dumps(config.protocol())) or cfg.get('model_spec')!=json.loads(json.dumps(config.MODELS[config.TASKS[task][0]])) or b!=model['bindings'] or
     b.get('catalog')!=config.sha(rows) or b.get('prompts')!=config.sha(prompts) or b.get('audio_plan')!=config.sha(plan) or b.get('reuse')!=config.sha(model['reuse']) or
     report.get('status')!='PASS' or report.get('identity_sha256')!=config.sha(cfg) or report.get('questions_sha256')!=config.file_sha(directory/'questions.jsonl') or
     report.get('model_state_unchanged')is not True or len(rows)!=config.ROWS or not raw.endswith(b'\n')):raise ValueError('incomplete/changed output identity')
 questions=[json.loads(line) for line in raw.splitlines()]
 if len(questions)!=config.ROWS or report.get('rows_completed')!=config.ROWS:raise ValueError('all1000 required')
 for q,r in zip(questions,rows):validate(q,r,task)
 events=[json.loads(line) for line in (directory/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
 if events!=[Journal.event(q) for q in questions]:raise ValueError('progress differs')
 count=sum(len(q['decisions']) for q in questions);reused=sum(d['provenance']['kind']=='reused' for q in questions for d in q['decisions'].values())
 if report.get('decisions_completed')!=count or report.get('decisions_reused')!=reused or report.get('decisions_new')!=count-reused:raise ValueError('counts differ')
 for i in sorted(set([*range(min(3,len(rows))),len(rows)-1])):
  if 'native_full' not in questions[i]['views']['r00']['audit']['validation']:raise ValueError('required native reference absent')
 return cfg,rows,prompts,plan,questions,report
