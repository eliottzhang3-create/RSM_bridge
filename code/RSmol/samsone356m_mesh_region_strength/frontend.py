"""Exact previous CPU frontend; read prior cache, write only new cache."""
import json
import torch
from samsone356m_mesh_l1424_mechanisms.frontend import Frontend as Parent
from samsone356m_mesh_mmar_analysis.storage import load_arrays
from samsone356m_mesh_mmar_analysis.frontend import tensor_sha
from . import config
class Frontend(Parent):
 def __init__(self,instance,a):
  super().__init__(instance,a.output_root);self.prior_cache=a.prior24_root/'_frontend_cache'
 def cached(self,kind,identity,producer):
  # Parent preprocessing and environment key are unchanged and protected by new parent_sources.
  folder=self.prior_cache/kind/config.sha(identity);path=folder/'receipt.json'
  if path.is_file():
   receipt=json.loads(path.read_text(encoding='utf-8'))
   if receipt['identity']!=identity:raise ValueError('historical cache identity differs')
   arrays=load_arrays(folder,receipt['artifact']);tensors={k:torch.from_numpy(v) for k,v in arrays.items()}
   if set(arrays)!=set(receipt['artifact']['arrays']) or any(not bool(torch.isfinite(v).all()) for v in tensors.values()):raise ValueError('historical cache invalid')
   return tensors,receipt['metadata'],True
  return super().cached(kind,identity,producer)
 def audio(self,path,meta,silence=False):
  value,audit=super().audio(path,meta,silence)
  expected=(1,50,self.instance.model.text_model.model.config.hidden_size)
  if value.shape!=expected or value.dtype!=torch.float32 or not bool(torch.isfinite(value).all()) or tensor_sha(value)!=audit['projected_sha256']:raise ValueError('finite native50 cache shape/dtype/fingerprint differs')
  return value,audit
