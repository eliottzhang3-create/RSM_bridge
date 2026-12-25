"""A-specific option matching and post-P2 temporal interventions."""
import torch
from . import branch,geometry
from samsone356m_mesh_mmar_analysis.engine import comparison_diagnostic

def option_weights(normal,shift,joint=False):
 values=[];audits=[]
 for i,info in enumerate(normal['fusion']):
  if info is None:
   values.append(normal['weights'][i]);audits.append(dict(active_options=[],applicable=False));continue
  ids=info['regions'];ix=[j for j,r in enumerate(ids)if r>=0]
  mapping=list(range(len(ids)))
  if len(ix)>1:
   for j,pos in enumerate(ix):mapping[pos]=ix[(j+shift)%len(ix)]
  beta=info['beta'];dist=info['distributions']
  used_beta=beta[mapping]if joint else beta
  value=(used_beta[...,None]*dist[mapping]).sum(0)
  values.append(value);audits.append(dict(active_options=[ids[j]for j in ix],mapping=mapping,applicable=len(ix)>1,
   fused_attention_change=comparison_diagnostic(normal['weights'][i],value),
   beta_option_spread=geometry.describe(beta[ix].std(0,unbiased=False))if ix else None,
   region_attention_spread=geometry.describe(dist[ix].std(0,unbiased=False))if ix else None))
 return torch.stack(values),audits

def run(module,normal,name,key,normal_delta):
 matched=name.endswith('-NormMatched');base=name.removesuffix('-NormMatched');audit={}
 if base.startswith('Option-'):
  joint=base.startswith('Option-Joint-');shift=int(base.rsplit('-',1)[1]);weights,audit['matching']=option_weights(normal,shift,joint)
  delta,_=branch.compose(module,normal,'v2a',weights=weights,gate=normal['gate'])
  audit.update(question_fixed=True,gate_fixed=True,beta_fixed=not joint)
 elif base.startswith('Time-'):
  seed=int(base.rsplit('-',1)[1]);_,maps=branch.shuffle_gate(normal['gate'],normal['counts'],key,seed)
  _,parts=branch.compose(module,normal,'v2a');ungated=module.gamma_logit.sigmoid()*parts['difference']
  source=normal_delta if base.startswith('Time-Entire-')else ungated
  moved=torch.stack([source[i,torch.tensor(m,device=source.device)]for i,m in enumerate(maps)])
  delta=moved if base.startswith('Time-Entire-')else normal['gate'][...,None]*moved
  audit.update(permutation=maps,post_P2=True,moved_window_fraction=[sum(j!=p for j,p in enumerate(m))/max(1,int((normal['counts'][i]>0).sum()))for i,m in enumerate(maps)],
   ungated_or_entire_sum=comparison_diagnostic(source.sum(1),moved.sum(1)),
   ungated_or_entire_norm=comparison_diagnostic(source.flatten(1).norm(dim=1),moved.flatten(1).norm(dim=1)))
 else:raise ValueError('unknown A addition: '+name)
 audit['normal_delta_change']=comparison_diagnostic(normal_delta,delta)
 if matched:delta,audit['normmatch']=branch.norm_match(delta,normal_delta)
 return delta,audit

def fusion_diagnostics(normal,query_regions,order):
 """No gold: region probability is stored in display and original-content order."""
 result=[]
 for segment,info in enumerate(normal['fusion']):
  if info is None:result.append(None);continue
  ids=info['regions'];active=normal['active'][segment];beta=info['beta'];p=info['prior']
  records=[]
  for i,r in enumerate(ids):
   records.append(dict(display_region=r,original_content_region=order[r]if r>=0 else -1,
    query_tokens=int((query_regions==r).sum()),beta=beta[i,:,active].tolist(),
    beta_mean=float(beta[i,:,active].mean())if bool(active.any())else None))
  bb=beta[:,:,active].double()
  result.append(dict(regions=records,active_windows=active.nonzero().flatten().tolist(),
   KL_to_prior=geometry.describe((bb*(bb.clamp_min(1e-300).log()-p.double().log()[:,None,None])).sum(0)),
   gate=geometry.describe(normal['gate'][segment,active]),gate_std=float(normal['gate'][segment,active].double().std(unbiased=False))if bool(active.any())else None))
 return result

def projector_outputs(module,projector,normal,parts):
 average=normal['context']['average'];conditioned=parts['conditioned'];mask=torch.ones(average.shape[:2],device=average.device,dtype=torch.long)
 p1device=next(projector.parameters()).device
 p1a,_=projector(average.to(p1device),mask.to(p1device));p2a,_=module.projector2(average,mask)
 p1c,_=projector(conditioned.to(p1device),mask.to(p1device));p2c,_=module.projector2(conditioned,mask)
 p1a=p1a.to(p2a.device);p1c=p1c.to(p2c.device)
 return dict(native_same_input=geometry.vector(p1a,p2a),conditioned_same_input=geometry.vector(p1c,p2c),
  P2_within_input_change=geometry.vector(p2a,p2c),comparison='same input P2 vs P1; no training-gradient inference')
