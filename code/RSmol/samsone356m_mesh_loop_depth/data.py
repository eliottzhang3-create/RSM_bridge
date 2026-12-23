"""Unchanged MMAR/BPE stream, plus gold-blind candidate ownership at actual offsets."""
import json
from samsone356m_mesh_l1424_mechanisms.data import catalog,rotations,verify_plan
from samsone356m_mesh_l1424_mechanisms.data import describe as base_describe
from samsone356m_mesh_mmar_analysis.data import normalize_provenance
from . import config
def base_description(d):return {k:v for k,v in d.items()if k not in('option_body_ids','option_label_ids','candidate_body_ends')}
def describe(instance,row):
 d=base_describe(instance,row);chunks=[];labels=[]
 def add(s,label):chunks.append(s);labels.extend([label]*len(s))
 add(row['question'].strip(),'question')
 for j,c in enumerate(row['choices']):
  add(' ','separator');add(chr(97+j)+')','label_'+str(j));add(' ','separator');add(c.strip(),'body_'+str(j))
 text=''.join(chunks).strip();labels=labels[:len(text)];normalized,labels=normalize_provenance(text,labels)
 normalized+=' answer: ';labels+=['answer']*len(' answer: ')
 if normalized!=d['normalized']:raise ValueError('candidate provenance changed native prompt')
 body=[-1]*52;label=[-1]*52
 for start,end in d['offsets']:
  touched={labels[k]for k in range(start,end)if not normalized[k].isspace()}
  if len(touched)>1:raise ValueError('ambiguous candidate BPE ownership')
  name=next(iter(touched),'separator');body.append(int(name[5:])if name.startswith('body_')else-1);label.append(int(name[6:])if name.startswith('label_')else-1)
 d.update(option_body_ids=body,option_label_ids=label,candidate_body_ends=[max((i for i,v in enumerate(body)if v==j),default=-1)for j in range(len(row['choices']))])
 return d
def prepare_plan(a,rows):
 path=a.audio_plan_json or a.output_root/'reference/audio_plan.json'
 plan=json.loads(path.read_text(encoding='utf-8'));verify_plan(rows,plan)
 if config.sha(plan)!=config.CANONICAL_PLAN_SHA:raise ValueError('canonical donor/source plan differs; no re-pairing')
 return plan
