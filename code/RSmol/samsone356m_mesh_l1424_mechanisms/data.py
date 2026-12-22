"""Native BPE regions and deterministic gold-blind same-source-fold audio donors."""
import hashlib
import math
import re
import urllib.parse
from pathlib import Path
from samsone356m_mesh_second_loop import data as old
from . import config

catalog=old.catalog
rotations=old.rotations
def describe(instance,row):
 d=old.describe(instance,row)
 groups=list(d['intervention_regions']);groups[0]='sep1';groups[51]='sep2'
 groups=['format' if v=='sep' else v for v in groups]
 if groups[-1]!='answer' or groups.count('sep1')!=1 or groups.count('sep2')!=1:raise ValueError('exact native2SEP/readout required')
 d['fine_regions']=groups
 return d
def source_key(row):
 u=urllib.parse.urlsplit(str(row['official_record'].get('url') or '').strip());host=u.netloc.lower().removeprefix('www.')
 if not host:return row['audio_relative']
 if 'youtube.com' in host:
  q=urllib.parse.parse_qs(u.query);return 'youtube:'+q['v'][0] if q.get('v') else 'youtube:'+u.path.rstrip('/')
 if host=='youtu.be':return 'youtube:'+u.path.strip('/')
 if 'bilibili.com' in host:
  m=re.search(r'/(BV[0-9A-Za-z]+|av[0-9]+)',u.path)
  if m:return 'bilibili:'+m.group(1)
 return host+u.path.rstrip('/')
def audio_plan(a,rows):
 from samsone356m_mesh_second_loop.frontend import inspect_audio
 metadata=[];keys=[source_key(r) for r in rows]
 groups=sorted(set(keys),key=lambda k:(hashlib.sha256(k.encode()).hexdigest(),k));fold={k:i%5 for i,k in enumerate(groups)}
 for row,key in zip(rows,keys):
  path=(a.audio_root/row['audio_relative']).resolve()
  if not path.is_relative_to(a.audio_root.resolve()):raise ValueError('audio escaped root')
  metadata.append(dict(inspect_audio(path),source_group=key,source_fold=fold[key],audio_relative=row['audio_relative']))
 donors=match_donors(metadata)
 result=[]
 for i,(meta,j) in enumerate(zip(metadata,donors)):
  donor=metadata[j];ratio=abs(donor['valid_samples']-meta['valid_samples'])/meta['valid_samples']
  result.append(dict(meta,row_index=i,donor_row=j,donor_id=rows[j]['id'],duration_relative_error=ratio,
   duration_band='within5pct' if ratio<=.05 else 'within10pct' if ratio<=.1 else 'within20pct' if ratio<=.2 else 'nearest_feasible_over20pct'))
 return result
def match_donors(metadata):
 """Deterministic augmenting bipartite matching; source/bytes/fold constraints hard, duration preference soft."""
 n=len(metadata);adj=[]
 for i,r in enumerate(metadata):
  possible=[j for j,s in enumerate(metadata) if j!=i and s['source_fold']==r['source_fold'] and s['source_group']!=r['source_group'] and s['encoded_sha256']!=r['encoded_sha256']]
  possible.sort(key=lambda j:(abs(math.log(metadata[j]['valid_samples']/r['valid_samples'])),config.sha((i,j))))
  if not possible:raise ValueError('no admissible donor for row '+str(i))
  adj.append(possible)
 owner={}
 def augment(i,seen):
  for j in adj[i]:
   if j in seen:continue
   seen.add(j)
   if j not in owner or augment(owner[j],seen):owner[j]=i;return True
  return False
 # Start constrained rows first; this is a duration-preferred feasible bijection, not a global optimum claim.
 for i in sorted(range(n),key=lambda i:(len(adj[i]),config.sha(i))):
  if not augment(i,set()):raise ValueError('no source-fold-local donor bijection')
 donors=[None]*n
 for j,i in owner.items():donors[i]=j
 if len(set(donors))!=n:raise ValueError('donors are not bijective')
 return donors

def verify_plan(rows,plan):
 if len(plan)!=len(rows):raise ValueError('audio plan coverage differs')
 keys=[source_key(r) for r in rows];groups=sorted(set(keys),key=lambda k:(hashlib.sha256(k.encode()).hexdigest(),k));fold={k:i%5 for i,k in enumerate(groups)}
 if len({r['donor_row'] for r in plan})!=len(rows):raise ValueError('donor plan not bijective')
 for i,(r,p) in enumerate(zip(rows,plan)):
  j=p['donor_row']
  if (p['row_index']!=i or p['audio_relative']!=r['audio_relative'] or p['source_group']!=keys[i] or p['source_fold']!=fold[keys[i]] or
      type(j)is not int or not 0<=j<len(rows) or j==i or p['donor_id']!=rows[j]['id'] or keys[i]==keys[j] or fold[keys[i]]!=fold[keys[j]] or
      p['encoded_sha256']==plan[j]['encoded_sha256'] or not 0<p['valid_samples']<=480000):raise ValueError('invalid source/fold/audio donor identity')
  if p['valid_samples']!=min((p['source_frames']*16000+p['source_rate']-1)//p['source_rate'],480000):raise ValueError('duration formula differs')
  ratio=abs(plan[j]['valid_samples']-p['valid_samples'])/p['valid_samples']
  band='within5pct' if ratio<=.05 else 'within10pct' if ratio<=.1 else 'within20pct' if ratio<=.2 else 'nearest_feasible_over20pct'
  if p['duration_relative_error']!=ratio or p['duration_band']!=band:raise ValueError('duration matching audit differs')
 return plan
