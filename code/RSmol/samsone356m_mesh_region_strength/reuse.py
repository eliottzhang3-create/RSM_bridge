"""Validate historical PASS decisions and import only mathematically identical endpoints."""
import copy,json
from samsone356m_mesh_l1424_mechanisms import config as old24,storage as storage24
from samsone356m_mesh_second_loop import config as old28,storage as storage28,data as data28
from . import config
def strip_fine(d):return {k:v for k,v in d.items() if k!='fine_regions'}
class Prior:
 def __init__(self,a,rows,descriptions,bindings):
  self.records={};self.identity=dict(status='DISABLED' if a.no_result_reuse else 'NO_PRIOR_DIRECTORY',sources={})
  if a.no_result_reuse:return
  selected=[]
  if a.variant=='l1424':
   for task in ('joint_mesh','sep'):
    directory=a.prior24_root/task/config.MODELS[a.variant]['run']/'step-4264'
    if directory.exists():
     cfg,rr,dd,plan,qq,report=storage24.complete(directory,task)
     if cfg.get('model_spec')!=json.loads(json.dumps(old24.MODELS['mesh'])) or cfg['bindings']['source']!=old24.source_identity():raise ValueError('wrong schema483 historical source/spec')
     if cfg['bindings']['audio_plan']!=bindings['audio_plan'] or dd!=descriptions:raise ValueError('prior483 plan/prompts differ')
     selected.append((task,directory,cfg,rr,dd,qq))
  else:
   directory=a.prior28_root/'s2only'/config.MODELS[a.variant]['run']/'step-4264'
   if directory.exists():
    cfg,rr,dd,qq,report=storage28.complete(directory,'s2only')
    if cfg.get('checkpoint_spec')!=old28.MODELS['s2only'] or cfg['bindings']['source']!=old28.source_identity() or cfg.get('variant')!='s2only':raise ValueError('wrong schema457 historical source/spec')
    if dd!=[strip_fine(d) for d in descriptions]:raise ValueError('prior457 native prompts differ')
    selected.append(('s2only',directory,cfg,rr,dd,qq))
  for key,directory,cfg,rr,dd,qq in selected:
   if rr!=rows or cfg['bindings']['checkpoint']!=bindings['checkpoint'] or cfg['bindings']['assets']!=bindings['assets']:raise ValueError('prior checkpoint/assets/catalog differ')
   if cfg['execution'].get('lm_device',cfg['execution'].get('device_type','cuda'))=='cpu':raise ValueError('CPU historical logits not admitted for GPU result reuse')
   self.records[key]=qq
   self.identity['sources'][key]=dict(run_config_sha256=config.file_sha(directory/'run_config.json'),questions_sha256=config.file_sha(directory/'questions.jsonl'),
    checkpoint_sha256=cfg['bindings']['checkpoint'],source_sha256=cfg['bindings']['source'])
  if selected:self.identity['status']='MATCHING_PASS_RESULTS'
 def get(self,index,shift,audio,name):
  key=oldname=None
  if 'joint_mesh' in self.records and name in ('full','early'):key,oldname='joint_mesh',f'{audio}/r{shift:02d}/{name}'
  if audio=='correct' and shift==0 and name in ('options/lambda_0','answer/lambda_0'):
   key='sep' if 'sep' in self.records else 's2only' if 's2only' in self.records else None
   oldname=('clean/' if key=='s2only' else '')+'drop_'+name.split('/')[0]
  if 's2only' in self.records and name in ('full','early'):
   if audio=='correct':key,oldname='s2only',('clean' if shift==0 else f'rotation_{shift:02d}')+'/'+name
   elif audio=='silence' and shift==0:key,oldname='s2only','silence/'+name
  if key is None or key not in self.records:return None
  value=copy.deepcopy(self.records[key][index]['decisions'][oldname])
  value['reuse_provenance']=dict(source=key,condition=oldname,row_record_sha256=self.records[key][index]['record_sha256'],**self.identity['sources'][key])
  return value
 def verify_audio(self,index,audio,meta):
  keys=('processed_waveform','processed_mask','features','encoded_sha256')
  if 'joint_mesh' in self.records:
   old=self.records['joint_mesh'][index]['input_provenance'][audio]
   if any(old[k]!=meta[k] for k in keys):raise ValueError('prior483 actual audio preprocessing differs')
  if 's2only' in self.records:
   item=self.records['s2only'][index]
   if audio=='correct':
    if any(item['audio'][k]!=meta[k] for k in keys):raise ValueError('prior457 correct audio preprocessing differs')
   elif audio=='silence':
    old=item['views']['silence']['audio']
    if any(old[k]!=meta[k] for k in keys if k in old):raise ValueError('prior457 silence preprocessing differs')
 def verify_prefix(self,index,shift,audio,prefix_sha256):
  if 'joint_mesh' in self.records:
   old=self.records['joint_mesh'][index]['audit']['views'][f'{audio}/r{shift:02d}']['prefix_sha256']
   if old!=prefix_sha256:raise ValueError('prior483 actual projected prefix differs')
  if 's2only' in self.records:
   view=('clean' if shift==0 else f'rotation_{shift:02d}') if audio=='correct' else 'silence' if audio=='silence' and shift==0 else None
   if view is not None and self.records['s2only'][index]['views'][view]['prefix_sha256']!=prefix_sha256:raise ValueError('prior457 actual projected prefix differs')
