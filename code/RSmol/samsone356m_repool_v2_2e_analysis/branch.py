"""Functional V2A/B/C interventions; trained parameters never mutated."""
import torch
from . import config

def extract_queries(module,states,regions):
 """Original learned QueryNorm/Q; per-region variable token inventory."""
 return {int(r):module.q(module.query_norm(states[regions==r])).reshape(-1,4,32).transpose(0,1)
  for r in sorted(set(regions[regions>=-1].tolist()))}

def coarse(raw,valid):
 grouped=raw.reshape(-1,50,10,3,384);mask=valid.reshape(-1,50,10,3)
 mean=(grouped*mask[...,None]).sum(3)/mask.sum(3).clamp_min(1)[...,None]
 return torch.where(mask[...,None],mean[...,None,:],grouped).reshape_as(raw)

def norm_match(changed,normal,threshold=1e-12):
 cn=changed.double().flatten(1).norm(dim=1);nn=normal.double().flatten(1).norm(dim=1)
 defined=(cn>threshold)|((cn<=threshold)&(nn<=threshold))
 scale=torch.where(cn>threshold,nn/cn.clamp_min(threshold),torch.ones_like(cn))
 return changed*scale.to(changed.dtype)[:,None,None],dict(defined=defined.tolist(),scale=scale.tolist(),normal_norm=nn.tolist(),intervention_norm=cn.tolist())

def shuffle_gate(gate,counts,key,seed):
 from samsone_stage1 import common
 result=gate.clone();maps=[]
 for segment in range(len(gate)):
  mapping=torch.arange(50,device=gate.device)
  generator=torch.Generator(device='cpu').manual_seed(int(common.sha((key,segment,seed))[:15],16))
  for count in sorted(set(counts[segment].tolist())):
   if count<=0:continue
   ids=(counts[segment]==count).nonzero().flatten()
   permutation=torch.randperm(len(ids),generator=generator).to(ids.device);mapping[ids]=ids[permutation]
  result[segment]=gate[segment,mapping];maps.append(mapping.tolist())
 return result,maps

def retrieve(module,queries,context,variant):
 raw=context['raw'];valid=context['valid'].reshape(-1,50,30);n=len(raw);counts=valid.sum(-1);present=counts>0
 keys=module.k(raw).reshape(n,50,30,4,32).permute(0,3,1,2,4)
 ids=sorted(queries);q=any(len(x[0])for x in queries.values());allp=[];allg=[];fusion=[]
 for segment in range(n):
  distributions=[];scores=[]
  if not ids:
   allp.append(raw.new_zeros(4,50,30));allg.append(raw.new_zeros(50));fusion.append(None);continue
  window_key=(keys[segment]*valid[segment][None,:,:,None]).sum(2)/counts[segment].clamp_min(1)[None,:,None]
  for region in ids:
   query=queries[region];total=raw.new_zeros(4,50,30)
   for chunk in query.split(32,dim=1):
    score=torch.einsum('hqd,hjtd->hqjt',chunk,keys[segment])*(32**-.5)
    score=score.masked_fill(~valid[segment][None,None],-torch.inf);score=torch.where(present[segment][None,None,:,None],score,torch.zeros_like(score))
    total+=(score.softmax(-1)*valid[segment][None,None]).sum(1)
   distributions.append(total/query.shape[1]);scores.append(torch.einsum('hd,hjd->hj',query.mean(1),window_key)*(32**-.5))
  choices=sum(r>=0 for r in ids);hasq=-1 in ids
  prior=raw.new_tensor([.5 if r==-1 and choices else .5/choices if r>=0 and hasq else 1/choices if r>=0 else 1. for r in ids])
  scores=torch.stack(scores);distributions=torch.stack(distributions);beta=(prior.log()[:,None,None]+module.fusion_scale[None,:,None]*scores).softmax(0)
  rg=2*torch.sigmoid(module.window_gate_scale[None,:,None]*scores+module.window_gate_bias[None,:,None])
  g=(beta*rg).sum(0).mean(0)*present[segment]
  allp.append((beta[...,None]*distributions).sum(0));allg.append(g)
  fusion.append(dict(scores=scores,beta=beta,prior=prior,region_gate=rg,distributions=distributions,regions=ids))
 return dict(context=context,weights=torch.stack(allp),gate=torch.stack(allg),fusion=fusion,counts=counts,active=present&q)

def compose(module,state,variant,weights=None,gate=None,detail=True,relevance=True,head_shift=0):
 raw=state['context']['raw'];average=state['context']['average'];valid=state['context']['valid'].reshape(-1,50,30);counts=state['counts'];active=state['active']
 weights=state['weights']if weights is None else weights;gate=state['gate']if gate is None else gate
 uniform=valid.to(raw.dtype)/counts.clamp_min(1)[...,None]
 heads=None;projected_heads=None
 if variant=='v2b':
  values=module.v(raw).reshape(-1,50,30,4,96).permute(0,3,1,2,4)
  use=weights.roll(head_shift,dims=1)if head_shift else weights
  heads=(values*((use-uniform[:,None])*active[:,None,:,None])[...,None]).sum(3)
  joined=heads.permute(0,2,1,3).reshape(-1,50,384);change=module.o(joined)
  projected_heads=torch.stack([torch.nn.functional.linear(heads[:,h],module.o.weight[:,h*96:(h+1)*96])for h in range(4)],1)
 else:
  grouped=raw.reshape(-1,50,30,384);mean=(grouped*valid[...,None]).sum(2)/counts.clamp_min(1)[...,None]
  change=(grouped*weights.mean(1)[...,None]).sum(2)-mean;change*=active[...,None]
 conditioned=average+(counts.to(raw.dtype)/30)[...,None]*change
 mask=torch.ones(average.shape[:2],device=raw.device,dtype=torch.long)
 za,_=module.projector2(average,mask);zn,_=module.projector2(conditioned,mask);difference=zn-za
 d=module.gamma_logit.sigmoid()*gate[...,None]*difference
 r=torch.zeros_like(d)
 if variant=='v2c':
  mean=(gate*active).sum(-1,keepdim=True)/active.sum(-1,keepdim=True).clamp_min(1)
  r=module.relevance_gamma_logit.sigmoid()*((gate-mean)*active)[...,None]*module.relevance_vector
 injected=(d if detail else d*0)+(r if relevance else r*0)
 return injected,dict(detail=d,relevance=r,difference=difference,conditioned=conditioned,heads=heads,projected_heads=projected_heads)

def intervention(module,normal,variant,name,key,normal_delta=None):
 matched=name.endswith('-NormMatched');base=name.removesuffix('-NormMatched');weights=normal['weights'];gate=normal['gate'];audit={}
 if base.startswith('Fixed-Fusion'):
  ww=[];gg=[]
  for i,info in enumerate(normal['fusion']):
   if info is None:ww.append(weights[i]);gg.append(gate[i]);continue
   beta=info['prior'][:,None,None].expand_as(info['beta']);ww.append((beta[...,None]*info['distributions']).sum(0));gg.append((beta*info['region_gate']).sum(0).mean(0)*normal['active'][i])
  weights=torch.stack(ww)
  if base=='Fixed-Fusion':gate=torch.stack(gg)
 elif base=='Mean-Gate':
  active=normal['active'];gate=(gate*active).sum(-1,keepdim=True)/active.sum(-1,keepdim=True).clamp_min(1);gate=gate*active
 elif base=='Unit-Gate':gate=normal['active'].to(gate.dtype)
 elif base.startswith('Shuffle-'):
  seed=int(base.rsplit('-',1)[1]);gate,mapping=shuffle_gate(gate,normal['counts'],key,seed);audit['permutation']=mapping
 elif base=='Head-Mean':weights=weights.mean(1,keepdim=True).expand_as(weights)
 detail=base!='Relevance-Only';relevance=base!='Detail-Only';shift=int(base.rsplit('-',1)[1])if base.startswith('Head-Swap-')else 0
 delta,parts=compose(module,normal,variant,weights,gate,detail,relevance,shift)
 if base.startswith('Shuffle-Detail-')or base.startswith('Shuffle-Relevance-'):
  _,original=compose(module,normal,variant)
  delta=parts['detail']+original['relevance']if base.startswith('Shuffle-Detail-')else original['detail']+parts['relevance']
 if matched:
  if normal_delta is None:normal_delta=compose(module,normal,variant)[0]
  delta,audit['normmatch']=norm_match(delta,normal_delta)
 return delta,audit

def scatter(entry,audio_delta):
 if audio_delta.shape!=(1,50,entry.shape[-1]):raise ValueError('one native50 audio residual')
 delta=torch.zeros_like(entry);delta[:,1:51]=audio_delta;return delta

def parameter_audit(module,projector):
 """Final trained values/scales only; no claims about historical gradients."""
 result=dict(gamma_logit=float(module.gamma_logit),gamma=float(module.gamma_logit.sigmoid()),
  fusion_scale=module.fusion_scale.tolist(),window_gate_scale=module.window_gate_scale.tolist(),window_gate_bias=module.window_gate_bias.tolist(),P2_vs_P1={},historical_training_gradients_available=False)
 reference=dict(projector.named_parameters())
 for name,p in module.projector2.named_parameters():
  a=p.detach().cpu().double();b=reference[name].detach().cpu().double();den=float(b.norm())
  result['P2_vs_P1'][name]=dict(P1_norm=den,P2_norm=float(a.norm()),difference_norm=float((a-b).norm()),relative_difference=float((a-b).norm())/den if den>1e-20 else None)
 if hasattr(module,'v'):
  for name in ('v','o'):
   w=getattr(module,name).weight.detach().cpu().double();identity=torch.eye(len(w),dtype=torch.float64)
   result[name]=dict(norm=float(w.norm()),distance_from_identity=float((w-identity).norm()))
 if hasattr(module,'relevance_vector'):result['relevance']=dict(gamma_logit=float(module.relevance_gamma_logit),gamma=float(module.relevance_gamma_logit.sigmoid()),vector_norm=float(module.relevance_vector.double().norm()),vector_RMS=float(module.relevance_vector.double().square().mean().sqrt()))
 return result
