"""Read-only input audit plus per-source CPU encoder/projector caches across jobs."""
import json
import contextlib
import os
import platform
import time
import torch
from samsone_stage1 import audio,common
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_mesh_mmar_analysis.frontend import model_digest,tensor_sha
from samsone356m_mesh_mmar_analysis.storage import save_arrays,load_arrays
from samsone356m_mesh_second_loop.frontend import Frontend as Original
from . import config

@contextlib.contextmanager
def cache_lock(folder):
 """Wait for another job encoding this exact key; task output locks remain nonblocking."""
 folder.mkdir(parents=True,exist_ok=True)
 with (folder/'.cache.lock').open('a+b') as stream:
  if stream.tell()==0:stream.write(b'0');stream.flush()
  stream.seek(0)
  if os.name=='nt':
   import msvcrt
   while True:
    try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);break
    except OSError:time.sleep(.1)
  else:
   import fcntl
   fcntl.flock(stream.fileno(),fcntl.LOCK_EX)
  try:yield
  finally:
   stream.seek(0)
   if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
   else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)

class Frontend(Original):
 def __init__(self,instance,output_root):
  super().__init__(instance);self.cache_root=output_root/'_frontend_cache'
  self.encoder_sha=model_digest(instance.model.audio_encoder);self.projector_sha=model_digest(instance.model.projector)
  self.environment=dict(torch=str(torch.__version__),python=platform.python_version(),threads=torch.get_num_threads(),source=config.source_identity())
 def cached(self,kind,identity,producer):
  folder=self.cache_root/kind/config.sha(identity)
  with cache_lock(folder):
   path=folder/'receipt.json'
   if path.exists():
    receipt=json.loads(path.read_text(encoding='utf-8'))
    if receipt.get('identity')!=identity:raise ValueError('frontend cache identity differs')
    arrays=load_arrays(folder,receipt['artifact'])
    if set(arrays)!=set(receipt['artifact']['arrays']):raise ValueError('cache array inventory differs')
    tensors={k:torch.from_numpy(v) for k,v in arrays.items()}
    if any(not bool(torch.isfinite(v).all()) for v in tensors.values()):raise ValueError('nonfinite cached tensor')
    return tensors,receipt['metadata'],True
   tensors,metadata=producer()
   artifact=save_arrays(folder,'values.npz',{k:v.detach().cpu().numpy() for k,v in tensors.items()})
   common.write_json(path,dict(identity=identity,artifact=artifact,metadata=metadata))
   return tensors,metadata,False
 def audio(self,path,meta,silence=False):
  identity=dict(kind='silence' if silence else 'correct',valid_samples=meta['valid_samples'],encoder_sha=self.encoder_sha,
   encoded_sha256=None if silence else meta['encoded_sha256'],environment=self.environment)
  def encoded():
   if silence:
    wave=torch.zeros(1,480000);mask=torch.zeros_like(wave);mask[:,:meta['valid_samples']]=1
   else:
    wave=audio.load_audio(path,sample_rate=16000)
    wave,mask=self.instance.to_mono(wave,torch.ones_like(wave));wave,mask=self.instance.crop_or_pad(wave,mask)
    if int(mask.sum())!=meta['valid_samples']:raise ValueError('resampled valid duration differs from header audit')
    if config.file_sha(path)!=meta['encoded_sha256']:raise ValueError('audio bytes changed during processing')
   with torch.inference_mode(),torch.autocast(device_type='cpu',enabled=False):
    features=self.instance.feature_extractor(wave,mask);pooled,amask=self.instance.model.audio_encoder(features)
   if pooled.shape!=(1,50,384) or not bool((amask==1).all()) or not bool(torch.isfinite(pooled).all()):raise ValueError('native encoder audio50 differs')
   return dict(pooled=pooled,mask=amask),dict(processed_waveform=tensor_fingerprint(wave),processed_mask=tensor_fingerprint(mask),
      features={k:tensor_fingerprint(v) for k,v in features.items()},silence=silence,valid_samples=meta['valid_samples'])
  values,metadata,encoder_reused=self.cached('encoder',identity,encoded)
  projid=dict(encoder_identity_sha256=config.sha(identity),projector_sha=self.projector_sha,environment=self.environment)
  def project():
   with torch.inference_mode(),torch.autocast(device_type='cpu',enabled=False):
    value,mask=self.instance.model.projector(values['pooled'],values['mask'])
   if value.shape!=(1,50,self.instance.model.text_model.model.config.hidden_size) or not bool((mask==1).all()):raise ValueError('native projector shape differs')
   return dict(projected=value),dict(projected_sha256=tensor_sha(value))
  projected,paudit,projector_reused=self.cached('projector',projid,project)
  return projected['projected'],dict(metadata,**paudit,encoder_cache_reused=encoder_reused,projector_cache_reused=projector_reused,
     encoder_identity_sha256=config.sha(identity),projector_identity_sha256=config.sha(projid),encoder_sha256=self.encoder_sha,projector_sha256=self.projector_sha)
