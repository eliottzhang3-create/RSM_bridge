"""Native actual-mask CPU frontend; cache raw1500 before per-model P1."""
import platform,torch
from samsone_stage1 import common,audio
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_mesh_mmar_analysis.frontend import model_digest,tensor_sha
from samsone356m_mesh_second_loop.frontend import Frontend as Prefix
from samsone356m_mesh_l1424_mechanisms.frontend import cache_lock
from . import util,data

class Frontend(Prefix):
 def __init__(self,instance,a,plan):
  super().__init__(instance);self.a=a;self.plan=plan
  self.encoder=model_digest(instance.model.audio_encoder);self.projector=model_digest(instance.model.projector)
  self.env=dict(torch=str(torch.__version__),python=platform.python_version(),threads=torch.get_num_threads(),backend=audio.BACKEND,device='cpu',dtype='float32')
 def cached(self,kind,key,producer):
  folder=(getattr(self.a,'frontend_cache_root',None)or self.a.output_root/'_frontend_cache')/kind/common.sha(key)
  with cache_lock(folder):
   receipt=folder/'receipt.json'
   if receipt.exists():
    r=util.read(receipt)
    if r['key']!=key:raise ValueError('frontend identity')
    values=util.load_arrays(folder/'values.npz',r['artifact']);return {k:torch.from_numpy(v)for k,v in values.items()},r['audit'],True
   values,audit=producer();artifact=util.save_arrays(folder/'values.npz',values);util.write(receipt,dict(key=key,artifact=artifact,audit=audit));return values,audit,False
 def encode_row(self,row):
  m=self.plan[row['row_index']];path=data.audio_path(self.a,row)
  if common.file_sha(path)!=m['encoded_sha256']:raise ValueError('audio checksum before frontend')
  key=dict(policy='native_actual_raw1500_v1',encoded=m['encoded_sha256'],actual_valid_samples=m['valid_samples'],encoder=self.encoder,environment=self.env)
  def encode():
   wave=audio.load_audio(path,sample_rate=16000);wave,mask=self.instance.to_mono(wave,torch.ones_like(wave));wave,mask=self.instance.crop_or_pad(wave,mask)
   actual=int(mask.sum())
   if actual!=m['valid_samples']:raise ValueError('actual mask changed from plan')
   captured=[];handle=self.instance.model.audio_encoder.encoder.register_forward_hook(lambda _m,_i,o:captured.append(o[0].detach()))
   try:
    with torch.inference_mode():features=self.instance.feature_extractor(wave,mask);pooled,nmask=self.instance.model.audio_encoder(features)
   finally:handle.remove()
   if len(captured)!=1 or captured[0].shape!=(1,1500,384)or pooled.shape!=(1,50,384)or not bool((nmask==1).all()):raise ValueError('one native raw1500/native50 encoding required')
   valid=torch.arange(1500)[None]<((actual+319)//320)
   return dict(raw=captured[0],average=pooled,valid=valid,native_mask=nmask),dict(valid_samples=actual,header_estimated=m['header_estimated_valid_samples'],waveform=tensor_fingerprint(wave),mask=tensor_fingerprint(mask),features={k:tensor_fingerprint(v)for k,v in features.items()},encoder_calls=1)
  values,audit,reused=self.cached('encoder',key,encode)
  def project():
   with torch.inference_mode():p,mask=self.instance.model.projector(values['average'],values['native_mask'])
   if p.shape[1]!=50 or not bool((mask==1).all()):raise ValueError('native P1 projection')
   return dict(projected=p),dict(projected_sha=tensor_sha(p))
  projected,paudit,preused=self.cached('projector',dict(encoder=common.sha(key),projector=self.projector,environment=self.env),project)
  if common.file_sha(path)!=m['encoded_sha256']:raise ValueError('audio changed during frontend')
  context=dict(raw=values['raw'],average=values['average'],valid=values['valid'])
  return projected['projected'],context,dict(audit,**paudit,encoder_key=common.sha(key),encoder_sha=self.encoder,projector_sha=self.projector,encoder_reused=reused,projector_reused=preused)

def native_context(context,query,length,device):
 from samsone356m_joint4_v2bc_eval.repool import regions
 if length-len(query['option_ids'])!=52:raise ValueError('single-clip original52 prefix expected')
 return dict(audio_raw=context['raw'].to(device),audio_average=context['average'].to(device),audio_valid_frames=context['valid'].to(device),
  audio_assignment=torch.zeros(1,dtype=torch.long,device=device),audio_positions=torch.arange(1,51,device=device)[None],query_regions=regions(query,length,device))
