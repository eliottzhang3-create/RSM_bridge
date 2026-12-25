"""Original readers/BPE and model-independent actual-duration/source plans."""
import collections,math
from samsone_stage1 import common,audio
from samsone356m_mmau_internal_analysis.data import catalog,audio_path,rotations,describe,components,mmau_donors
from samsone356m_mesh_l1424_mechanisms.data import source_key
from . import util

def task_name(row):return row.get('task')or row['official_record'].get('category','unknown')
def query_support(row):
 # The native template strips non-ASCII after lowercasing; empty normalized
 # regions must not change the Question/choice fusion prior in Query-Donor.
 def nonempty(text):return any(not c.isspace()for c in text.strip().lower().encode('ascii','ignore').decode('ascii'))
 return tuple([-1]if nonempty(row['question'])else[])+tuple(i for i,c in enumerate(row['choices'])if nonempty(c))
def prepare_plan(a,rows,instance):
 catalog_sha=common.sha(rows)
 if a.plan_json.exists():
  doc=util.read(a.plan_json)
  if doc.get('schema')!=1 or doc.get('catalog_sha256')!=catalog_sha:raise ValueError('sealed actual-duration plan/catalog differs')
  if doc.get('seal')!=common.sha({k:v for k,v in doc.items()if k!='seal'}):raise ValueError('plan seal')
  verify(rows,doc['rows'])
  for r,m in zip(rows,doc['rows']):
   path=audio_path(a,r)
   if path.stat().st_size!=m['encoded_bytes']or common.file_sha(path)!=m['encoded_sha256']:raise ValueError('plan audio bytes changed')
  return doc
 import torch
 from samsone356m_mesh_second_loop.frontend import inspect_audio
 metadata=[]
 for row in rows:
  path=audio_path(a,row);m=inspect_audio(path);wave=audio.load_audio(path,sample_rate=16000)
  wave,mask=instance.to_mono(wave,torch.ones_like(wave));wave,mask=instance.crop_or_pad(wave,mask);actual=int(mask.sum())
  if not 0<actual<=480000 or not bool((mask[:,:actual]==1).all())or not bool((mask[:,actual:]==0).all()):raise ValueError('actual contiguous native mask required')
  m.update(header_estimated_valid_samples=m['valid_samples'],valid_samples=actual,source_group=source_key(row),audio_relative=row['audio_relative'])
  metadata.append(m)
 paired_rows=[dict(r,task=task_name(r))for r in rows]
 donors,owners=mmau_donors(paired_rows,metadata);groups=components(metadata,donors)
 if len(groups)<5:raise ValueError('too few independent donor components')
 sizes=[0]*5;folds={};labels={};members={}
 for ids in sorted(groups,key=lambda ids:(-len(ids),common.sha(ids))):
  fold=min(range(5),key=lambda i:(sizes[i],i));sizes[fold]+=len(ids);label=common.sha(sorted(rows[i]['id']for i in ids))
  for i in ids:folds[i]=fold;labels[i]=label;members[i]=ids
 plan=[]
 for i,m in enumerate(metadata):
  candidates=[j for j in members[i]if owners[j]!=owners[i]and metadata[j]['encoded_sha256']!=m['encoded_sha256']and task_name(rows[j])==task_name(rows[i])and len(rows[j]['choices'])==len(rows[i]['choices'])and query_support(rows[j])==query_support(rows[i])and (rows[j]['question'],rows[j]['choices'])!=(rows[i]['question'],rows[i]['choices'])]
  q=min(candidates,key=lambda j:(abs(len(rows[j]['prompt'])-len(rows[i]['prompt'])),common.sha((rows[i]['id'],rows[j]['id']))))if candidates else None
  j=donors[i];plan.append(dict(m,row_index=i,source_group='source_'+str(owners[i]),source_fold=folds[i],dependency_component=labels[i],donor_row=j,query_donor_row=q,
   duration_relative_error=abs(metadata[j]['valid_samples']-m['valid_samples'])/m['valid_samples'],task=task_name(rows[i]),query_eligibility='sameK_sameTask_independentSource_withinAudioDonorComponent'if q is not None else'no_eligible_donor'))
 subset=select_subset(rows,plan,300)
 for i,m in enumerate(plan):m['restore_selected']=i in subset
 verify(rows,plan);doc=dict(schema=1,catalog_sha256=catalog_sha,rows=plan,restore_rows=sorted(subset),policy='actual_native_mask_gold_blind_source_pairs_query_same_component_stratified300_v1')
 doc['seal']=common.sha(doc)
 with util.lock(a.plan_json.parent):util.immutable(a.plan_json,doc)
 return doc

def select_subset(rows,plan,count):
 buckets=collections.defaultdict(list)
 for i,(r,m)in enumerate(zip(rows,plan)):
  key=(task_name(r),r.get('difficulty','unknown'),len(r['choices']),int(math.log2(max(m['valid_samples']/16000,1))))
  buckets[key].append(i)
 for ids in buckets.values():ids.sort(key=lambda i:common.sha(('restore300',rows[i]['id'])))
 keys=sorted(buckets,key=str);selected=[];sources=set()
 for unique in (True,False):
  while len(selected)<min(count,len(rows)):
   progress=False
   for key in keys:
    candidates=[i for i in buckets[key]if i not in selected and(not unique or plan[i]['source_group']not in sources)]
    if candidates:
     i=candidates[0];selected.append(i);sources.add(plan[i]['source_group']);progress=True
     if len(selected)==min(count,len(rows)):break
   if not progress:break
 return set(selected)

def verify(rows,plan):
 if len(rows)!=len(plan)or len(rows)!=1000:raise ValueError('full1000 catalog/plan required')
 sourcefold={};labels={}
 for i,m in enumerate(plan):
  if m['row_index']!=i or not 0<m['valid_samples']<=480000:raise ValueError('plan row/length')
  source=m['source_group'];fold=m['source_fold']
  if source in sourcefold and sourcefold[source]!=fold:raise ValueError('source fold leak')
  sourcefold[source]=fold
  for j in (m['donor_row'],m['query_donor_row']):
   if j is None:continue
   other=plan[j]
   if i==j or other['source_group']==source or other['encoded_sha256']==m['encoded_sha256']or other['source_fold']!=fold or other['dependency_component']!=m['dependency_component']or task_name(rows[i])!=task_name(rows[j]):raise ValueError('donor/source/fold identity')
  q=m['query_donor_row']
  if q is not None and(len(rows[q]['choices'])!=len(rows[i]['choices'])or query_support(rows[q])!=query_support(rows[i])):raise ValueError('query donor K/support')
  labels.setdefault(m['dependency_component'],set()).add(fold)
 if any(len(s)!=1 for s in labels.values())or len(labels)<5:raise ValueError('component folds')
 if sum(m['restore_selected']for m in plan)!=300:raise ValueError('restore300 coverage')

def query_description(instance,row):
 from samsone356m_joint4_v2bc_eval.repool_query import describe as query
 return query(instance,row)
