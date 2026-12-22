"""One normal trunk per input; real full-sequence Coda for each regional strength."""
import copy,importlib
import torch
from samsone356m_mesh_mmar_analysis.engine import Engine as Base,comparison_diagnostic
from samsone356m_mesh_mmar_analysis.metrics import decision
from samsone356m_mesh_second_loop.storage import decorate,validate_decision
from . import config

def distribution(v):
 v=v.detach().double().flatten()
 if not v.numel() or not bool(torch.isfinite(v).all()):raise ValueError('empty/nonfinite state diagnostic')
 q=torch.quantile(v,torch.tensor([.05,.5,.95],dtype=torch.float64,device=v.device))
 return dict(n=v.numel(),mean=float(v.mean()),min=float(v.min()),p05=float(q[0]),median=float(q[1]),p95=float(q[2]),max=float(v.max()))
def cosine(a,b):
 return ((a*b).sum(-1)/(a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1e-300)).clamp(-1,1)

class Engine(Base):
 def __init__(self,instance,variant):
  super().__init__(instance,'mesh');self.variant=variant;self.stop=config.MODELS[variant]['stop']
  package='samsone356m_mesh_l14_24x2_stage2_from_released' if variant=='l1424' else 'samsone356m_mesh_l14_28x2_stage2_from_released'
  if type(self.core) is not importlib.import_module(package+'.recurrent').MeshDecoder:raise ValueError('exact trained decoder class required')
 def select(self,d,region):
  names={'options':('options',),'answer':('answer',),'options_answer':('options','answer'),'readout':()}.get(region)
  if names is None:raise ValueError('unknown intervention region')
  result=torch.tensor([r in names for r in d['fine_regions']],dtype=torch.bool,device=self.valid.device)
  if region=='readout':result[-1]=True
  if not bool(result.any()):raise ValueError('required region empty')
  return result
 def normal(self,prefix):
  h=prefix*self.valid;memory=torch.stack([h,*[torch.zeros_like(h) for _ in range(4)]],1)
  value=self.blocks(h,range(13));w=self.route('write_pre',value);r=self.route('read_pre',value)
  memory=self.write(memory,value,w);q0=self.read(memory,r)*self.valid
  v0=self.blocks(q0,range(13,self.stop));w0=self.route('write_0',q0);r0=self.route('read_0',q0)
  memory=self.write(memory,v0,w0);q=self.read(memory,r0)*self.valid
  w1=self.route('write_1',q);rf=self.route('read_final',q);early=self.read(memory,rf)*self.valid
  v1=self.blocks(q,range(13,self.stop));full=self.read(self.write(memory,v1,w1),rf)*self.valid
  return dict(early=early,full=full,value=v1,write=w1,read=rf,alpha=(w1*rf).sum(-1))
 def coda(self,h):
  value=self.blocks(h,range(self.stop,32));value=self.core.norm(value)*self.valid
  return self.lm.lm_head(value[:,-1])[0]
 def intervene(self,state,d,region,value):
  if value==1:return state['full']
  selected=self.select(d,region)
  value_tensor=state['early'] if value==0 else state['early']+value*(state['full']-state['early'])
  return torch.where(selected[None,:,None],value_tensor,state['full'])
 def geometry(self,state,d):
  out={};delta=state['full']-state['early']
  for region in config.REGIONS:
   selected=self.select(d,region);e=state['early'][0,selected].double();dv=delta[0,selected].double();v=state['value'][0,selected].double()
   w,r=(state[key][0,selected].double() for key in ('write','read'))
   out[region]=dict(tokens=int(selected.sum()),positions=selected.nonzero().flatten().cpu().tolist(),
    alpha=distribution(state['alpha'][0,selected]),raw_Core_output_norm=distribution(v.norm(dim=-1)),
    early_norm=distribution(e.norm(dim=-1)),actual_delta_norm=distribution(dv.norm(dim=-1)),
    relative_delta=distribution(dv.norm(dim=-1)/e.norm(dim=-1).clamp_min(1e-300)),delta_early_cosine=distribution(cosine(dv,e)),
    write_slot_mean=w.mean(0).cpu().tolist(),read_slot_mean=r.mean(0).cpu().tolist())
  return out
 def intervention_geometry(self,h,state,d,region,lam):
  selected=self.select(d,region);norm=self.core.layers[self.stop].input_layernorm
  early=state['early'][0,selected].double();actual=h[0,selected].double();full=state['full'][0,selected].double()
  hn=norm(h[:,selected])[0].double();fn=norm(state['full'][:,selected])[0].double()
  return dict(region=region,lambda_value=lam,tokens=int(selected.sum()),
   residual_norm=distribution(actual.norm(dim=-1)),effective_increment_norm=distribution((actual-early).norm(dim=-1)),
   relative_to_early=distribution((actual-early).norm(dim=-1)/early.norm(dim=-1).clamp_min(1e-300)),
   cosine_to_full=distribution(cosine(actual,full)),post_RMSNorm_cosine_to_full=distribution(cosine(hn,fn)),
   post_RMSNorm_distance_to_full=distribution((hn-fn).norm(dim=-1)),scaled_alpha=distribution(state['alpha'][0,selected]*lam),
   first_Coda_layer=self.stop+1,RMSNorm_eps=float(norm.variance_epsilon))
 def record(self,z,row,d,order):
  result=decorate(decision(z,row,d['candidate_ids']),order)
  result['content_aligned_logits']=[result['candidate_logits'][order.index(j)] for j in range(len(order))]
  return result
 def collect(self,prefix,mask,row,d,order,prior=None,index=0,shift=0,audio='correct',verify=False):
  self.prepare(prefix,mask);out={};audit=dict(validation={},interventions={},reuse_checks={});normal_trace=[*range(13),*range(13,self.stop),*range(13,self.stop)]
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   self.start();state=self.normal(prefix);self.checked(normal_trace,config.ROUTERS,0)
   audit['normal_trunk']=dict(layer_trace=normal_trace,router_trace=list(config.ROUTERS),final_norm_calls=0,computed_once_per_input=True)
   audit['validation']['delta_identity']=comparison_diagnostic(state['full']-state['early'],state['alpha'][:,:,None]*state['value'])
   full_z=None
   for name,meta in config.conditions(self.variant).items():
    h=state[name] if name in ('full','early') else self.intervene(state,d,meta['region'],meta['lambda_value'])
    saved=prior.get(index,shift,audio,name) if prior else None
    z=None
    if saved is None or verify:
     self.start();z=self.coda(h);self.checked(range(self.stop,32),[],1)
    if saved is None:
     record=self.record(z,row,d,order);provenance=dict(kind='computed',Coda_layers=list(range(self.stop,32)))
    else:
     record=copy.deepcopy(saved);provenance=dict(kind='reused',**record.pop('reuse_provenance'))
     original_row=dict(row,gold_slot=None if row['gold_slot'] is None else order[row['gold_slot']])
     validate_decision(record,original_row,order)
     record['content_aligned_logits']=[record['candidate_logits'][order.index(j)] for j in range(len(order))]
     if z is not None:
      old=torch.tensor(record['candidate_logits'],device=z.device,dtype=z.dtype);cur=z[d['candidate_ids']]
      audit['reuse_checks'][name]=dict(comparison_diagnostic(cur,old),prediction_equal=int(cur.argmax())==record['predicted_slot'])
    record['trajectory']=dict(branch_layers=list(range(self.stop,32)),router_trace=[],final_norm_calls=1,full_sequence=True,cache_slots=0,
     current_Coda_executed=z is not None,effective_native_blocks=32 if name=='early' else 13+2*(self.stop-13)+(32-self.stop))
    record['provenance']=provenance;out[name]=record
    if name=='full':full_z=z
    if name not in ('full','early'):audit['interventions'][name]=self.intervention_geometry(h,state,d,meta['region'],meta['lambda_value'])
   if verify:
    if full_z is None:raise ValueError('verified Full must be computed')
    native=self.native_logits(prefix,mask)
    audit['validation']['native_full']=dict(comparison_diagnostic(full_z,native),argmax_equal=int(full_z.argmax())==int(native.argmax()))
    # Endpoints use exact stored HE/HF; reconstruction order only diagnosed.
    reconstructed=state['early']+(state['full']-state['early']);self.start();z=self.coda(reconstructed);self.checked(range(self.stop,32),[],1)
    audit['validation']['reconstructed_lambda1']=dict(comparison_diagnostic(z,full_z),argmax_equal=int(z.argmax())==int(full_z.argmax()))
   audit['regions']=self.geometry(state,d)
  self.unchanged_objects()
  if set(out)!=set(config.conditions(self.variant)):raise ValueError('strength grid incomplete')
  return out,audit
