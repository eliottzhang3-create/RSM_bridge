"""Durable task-local records; every saved metric and artifact is independently validated."""
import json
import math
from samsone_stage1 import common
from samsone_eval.storage import recover,append_line,output_lock,claim_output
from samsone356m_mesh_second_loop.storage import validate_decision
from samsone356m_mesh_mmar_analysis.storage import immutable_json,save_arrays,load_arrays
from . import config

def validate(item,row,task,directory=None):
 if item.get('row_index')!=row['row_index'] or item.get('id')!=row['id'] or item.get('sample_sha256')!=config.sha(row) or item.get('record_sha256')!=config.sha({k:v for k,v in item.items() if k!='record_sha256'}):raise ValueError('record sample/checksum differs')
 expected=config.inventory(task,row)
 if set(item.get('decisions',{}))!=set(expected):raise ValueError('task condition inventory differs')
 for name,d in item['decisions'].items():
  validate_decision(d,row,expected[name]['order'])
  order=expected[name]['order']
  if d.get('content_aligned_logits')!=[d['candidate_logits'][order.index(j)] for j in range(len(order))]:raise ValueError('content-aligned logits differ')
  t=d.get('trajectory',{})
  start=0 if task=='joint_baseline' else 24
  if task=='coda':
   if '_L' in name:start=int(name.rsplit('_L',1)[1])
   elif name=='self_coda':start=28
  if (t.get('final_norm_calls')!=1 or t.get('cache_slots')!=0 or not t.get('full_sequence') or
      t.get('branch_layers')!=list(range(start,32)) or t.get('router_trace')!=[]):raise ValueError('invalid computation trajectory')
 if config.TASKS[task][1]=='sep':
  if not item.get('sep_vectors'):raise ValueError('SEP directions not saved')
  if directory is not None:load_arrays(directory,item['sep_vectors'])
 if not item.get('input_provenance') or 'correct' not in item['input_provenance']:raise ValueError('input provenance missing')
 json.dumps(item,allow_nan=False)

class Journal:
 def __init__(self,directory,rows,task):
  self.directory,self.catalog,self.task=directory,rows,task
  self.path=directory/'questions.jsonl';self.progress=directory/'progress.jsonl';self.rows=recover(self.path)
  if len(self.rows)>len(rows):raise ValueError('excess rows')
  for q,r in zip(self.rows,rows):validate(q,r,task,directory)
  events=recover(self.progress);wanted=[self.event(r) for r in self.rows]
  if events!=wanted[:len(events)] or len(events)>len(wanted):raise ValueError('progress mismatch')
  for e in wanted[len(events):]:append_line(self.progress,e)
 @staticmethod
 def event(q):return dict(row_index=q['row_index'],id=q['id'],record_sha256=q['record_sha256'])
 def append(self,item):
  if len(self.rows)>=len(self.catalog):raise ValueError('journal complete')
  item={k:v for k,v in item.items() if k!='record_sha256'};item['record_sha256']=config.sha(item)
  validate(item,self.catalog[len(self.rows)],self.task,self.directory)
  append_line(self.path,item);self.rows.append(item);append_line(self.progress,self.event(item))

def complete(directory,task):
 directory=__import__('pathlib').Path(directory)
 cfg=json.loads((directory/'run_config.json').read_text(encoding='utf-8'));report=json.loads((directory/'analysis_report.json').read_text(encoding='utf-8'))
 rows=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'));prompts=json.loads((directory/'prompts.json').read_text(encoding='utf-8'));plan=json.loads((directory/'audio_plan.json').read_text(encoding='utf-8'))
 raw=(directory/'questions.jsonl').read_bytes();audit=json.loads((directory/'model_audit.json').read_text(encoding='utf-8'))
 if (cfg.get('task')!=task or cfg.get('protocol')!=json.loads(json.dumps(config.protocol())) or cfg.get('model_spec')!=json.loads(json.dumps(config.MODELS[config.TASKS[task][0]])) or
     cfg.get('bindings')!=audit.get('bindings') or cfg['bindings']['catalog']!=config.sha(rows) or cfg['bindings']['prompts']!=config.sha(prompts) or cfg['bindings']['audio_plan']!=config.sha(plan) or
     report.get('status')!='PASS' or report.get('identity_sha256')!=config.sha(cfg) or not report.get('model_state_unchanged') or
     len(rows)!=config.ROWS or not raw.endswith(b'\n') or report.get('questions_sha256')!=config.file_sha(directory/'questions.jsonl')):raise ValueError('incomplete/changed task identity')
 questions=[json.loads(line) for line in raw.splitlines()]
 if len(questions)!=config.ROWS or report.get('rows_completed')!=config.ROWS:raise ValueError('full1000 required')
 for q,r in zip(questions,rows):validate(q,r,task,directory)
 events=[json.loads(line) for line in (directory/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
 if events!=[Journal.event(q) for q in questions]:raise ValueError('final progress differs')
 if report.get('decisions_completed')!=sum(len(q['decisions']) for q in questions):raise ValueError('decision count differs')
 for i in sorted(set([*range(min(3,len(questions))),len(questions)-1])):
  if 'native_full' not in questions[i]['audit']['validation']:raise ValueError('required native diagnostic missing')
 return cfg,rows,prompts,plan,questions,report
