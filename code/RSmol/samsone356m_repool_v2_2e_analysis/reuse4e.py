"""Verified read-only import of the previous 8528 main experiment."""
import copy
import numpy as np
import torch
from samsone_stage1 import common
from . import config,util,branch,additions
from .reference import compatible

def load(a,admitted):
 if not a.legacy_4e_root:return None
 from samsone356m_repool_v2_internal_analysis import storage as oldstorage
 from samsone356m_repool_v2_internal_analysis import config as oldconfig
 d=a.legacy_4e_root/'formal'/f'v2a_{a.benchmark}_main'/config.registration('v2a',8528)['run']/'step-8528'
 cfg,report,records=oldstorage.complete(d,f'v2a_{a.benchmark}_main')
 if cfg['bindings']['checkpoint']!=admitted['bindings']['checkpoint']:raise ValueError('legacy4E checkpoint differs')
 cat=util.read(d/'input_catalog.json');result={}
 for r in records:
  result[r['row_index']]=dict(catalog=cat[r['row_index']],views=r['views'],provenance=r['input_provenance'],decisions=r['decisions'],
   donor_frontend=r['donor_frontend'],artifacts=r['artifacts'],record_sha256=r['record_sha256'])
 return dict(rows=result,directory=d,receipt=dict(source_binding=cfg['binding_hash'],questions_sha256=report['questions_sha256'],protocol=oldconfig.protocol()))

def take(source,index,row,d,prefix_sha,provenance,donor_audit,shift,module,projector,context):
 if source is None:return None
 old=source['rows'].get(index)
 adapted=None if old is None else dict(old,provenance=dict(old['provenance'],processed_waveform=old['provenance'].get('waveform'),processed_mask=old['provenance'].get('mask'),projected_sha256=old['provenance'].get('projected_sha'),encoder_sha256=old['provenance'].get('encoder_sha'),projector_sha256=old['provenance'].get('projector_sha'),silence=False))
 ok,reason=compatible(adapted,row,d,prefix_sha,provenance,shift)
 if not ok:return None
 # Same donor's encoded/processed input, not merely a matching duration.
 for key in ('waveform','mask','features','valid_samples','encoder_sha','projector_sha','projected_sha'):
  if old['donor_frontend'].get(key)!=donor_audit.get(key):return None
 names=('Early','Full','RePool-Off','RePool-Donor');result={c:copy.deepcopy(old['decisions'][f'r{shift:02d}/'+c])for c in names}
 audit=copy.deepcopy(old['views'][f'r{shift:02d}']['audit']);audit['legacy_4e_reuse']=dict(record_sha256=old['record_sha256'],reason=reason,source_binding=source['receipt']['source_binding'])
 arrays={}
 if shift==0:
  artifact=old['artifacts'][0];arrays=util.load_arrays(source['directory']/artifact['relative'],artifact)
  normal=dict(context=context,weights=torch.as_tensor(arrays['weights'],device=context['raw'].device),gate=torch.as_tensor(arrays['window_gate'],device=context['raw'].device),counts=context['valid'].reshape(-1,50,30).sum(-1))
  normal['active']=(normal['counts']>0)&bool(any(v=='question'for v in d['fine_regions'])or any(v>=0 for v in d['option_body_ids']))
  with torch.inference_mode():
   _,parts=branch.compose(module,normal,'v2a');audit['projector_output_offsets']=additions.projector_outputs(module,projector,normal,parts)
 return result,audit,arrays,None
