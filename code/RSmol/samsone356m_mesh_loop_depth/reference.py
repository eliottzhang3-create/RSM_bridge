"""CPU-only import of existing A457 Early/Full decisions, never model inference."""
import copy,json
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_region_strength import config as oldconfig,storage as oldstorage
from samsone356m_mesh_second_loop.storage import validate_decision
from samsone_eval.storage import append_line,output_lock
from samsone356m_mesh_mmar_analysis.storage import immutable_json
from . import config
FILES=('input_catalog.json','prompts.json','audio_plan.json',*('a_'+a+'.jsonl'for a in config.AUDIOS),'identity.json')
def identity(root):
 directory=Path(root)/'reference';doc=json.loads((directory/'identity.json').read_text(encoding='utf-8'))
 for n,v in doc['files'].items():
  p=directory/n
  if p.stat().st_size!=v['bytes']or config.file_sha(p)!=v['sha256']:raise ValueError('A reference changed: '+n)
 return doc
def prepare(a):
 directory=a.output_root/'reference'
 with output_lock(directory):
  if(directory/'identity.json').is_file():
   doc=identity(a.output_root)
   for audio,proof in doc['sources'].items():
    old=a.reference_root/('l1428_'+audio)/oldconfig.MODELS['l1428']['run']/'step-4264'
    if config.file_sha(old/'questions.jsonl')!=proof['questions_sha256']or config.file_sha(old/'run_config.json')!=proof['run_config_sha256']:raise ValueError('historical A source changed')
   return doc
  sources={};inputs=None;count=0
  for audio in config.AUDIOS:
   task='l1428_'+audio;old=a.reference_root/task/oldconfig.MODELS['l1428']['run']/'step-4264'
   cfg,rows,prompts,plan,questions,report=oldstorage.complete(old,task)
   current=(config.sha(rows),config.sha(prompts),config.sha(plan),cfg['bindings']['checkpoint'])
   if inputs is not None and current!=inputs:raise ValueError('A audio conditions differ')
   inputs=current
   if config.sha(plan)!=config.CANONICAL_PLAN_SHA or cfg['model_spec']['schema']!=457:raise ValueError('A457 canonical inputs required')
   for name,value in(('input_catalog.json',rows),('prompts.json',prompts),('audio_plan.json',plan)):immutable_json(directory/name,value)
   proof=dict(questions_sha256=config.file_sha(old/'questions.jsonl'),run_config_sha256=config.file_sha(old/'run_config.json'),checkpoint_sha256=cfg['bindings']['checkpoint'],source_sha256=cfg['bindings']['source'])
   sources[audio]=proof;target=directory/('a_'+audio+'.jsonl');temporary=target.with_suffix('.jsonl.tmp')
   if temporary.exists():temporary.unlink()
   for row,q in zip(rows,questions):
    ds={}
    for shift in range(len(row['choices'])):
     for name,exit in(('early','E1'),('full','E2')):
      oldname=f'r{shift:02d}/'+name;v=copy.deepcopy(q['decisions'][oldname]);v['provenance']=dict(kind='reused',condition=oldname,row_record_sha256=q['record_sha256'],**proof);ds[f'r{shift:02d}/'+exit]=v;count+=1
    record=dict(row_index=row['row_index'],id=row['id'],sample_sha256=config.sha(row),audio=audio,input_provenance=q['input_provenance'],views={n:{k:v[k]for k in('order','prefix_sha256','description_sha256')}for n,v in q['views'].items()},decisions=ds)
    record['record_sha256']=config.sha(record);append_line(temporary,record)
   temporary.replace(target)
  files={n:dict(bytes=(directory/n).stat().st_size,sha256=config.file_sha(directory/n))for n in FILES if n!='identity.json'}
  doc=dict(schema=1,model='A457 R2M5 original',sources=sources,files=files,decisions=count,model_inference_run=False)
  common.write_json(directory/'identity.json',doc);return doc
def validate(root):
 doc=identity(root);directory=Path(root)/'reference';rows=json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'));count=0
 if len(rows)!=config.ROWS:raise ValueError('A reference incomplete')
 for audio in config.AUDIOS:
  with(directory/('a_'+audio+'.jsonl')).open(encoding='utf-8')as stream:
   for i,row in enumerate(rows):
    line=stream.readline()
    if not line:raise ValueError('A missing row')
    q=json.loads(line);k=len(row['choices'])
    if q['row_index']!=i or q['id']!=row['id']or q['sample_sha256']!=config.sha(row)or q['record_sha256']!=config.sha({n:v for n,v in q.items()if n!='record_sha256'})or set(q['decisions'])!={f'r{s:02d}/E{e}'for s in range(k)for e in(1,2)}:raise ValueError('A row identity/coverage changed')
    for name,d in q['decisions'].items():
     s=int(name.split('/')[0][1:]);order=list(range(s,k))+list(range(s));validate_decision(d,row,order);count+=1
   if stream.readline():raise ValueError('A extra row')
 if count!=doc['decisions']:raise ValueError('A decision count differs')
 return doc
