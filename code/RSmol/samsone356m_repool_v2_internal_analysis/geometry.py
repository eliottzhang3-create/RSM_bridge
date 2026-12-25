"""Regional Full-Off geometry and candidate difference energy, no logit lens."""
import torch
from . import config

def describe(x):
 x=x.detach().double().flatten()
 if not x.numel():return dict(n=0,mean=None,p05=None,median=None,p95=None)
 if not bool(torch.isfinite(x).all()):raise ValueError('nonfinite geometry')
 q=torch.quantile(x,x.new_tensor([.05,.5,.95]));return dict(n=x.numel(),mean=float(x.mean()),p05=float(q[0]),median=float(q[1]),p95=float(q[2]))

def masks(d):
 fine=d['fine_regions'];out={r:torch.tensor([v==r for v in fine])for r in ('audio','question','answer','sep1','sep2','format')}
 out['option_body']=torch.tensor([v>=0 for v in d['option_body_ids']]);out['option_label']=torch.tensor([v>=0 for v in d['option_label_ids']]);out['options']=out['option_body']|out['option_label'];out['options_answer']=out['option_body']|out['answer'];out['readout']=torch.arange(len(fine))==len(fine)-1;out['all']=torch.ones(len(fine),dtype=torch.bool)
 return out

def vector(a,b,norm=None):
 a=a.detach().double();b=b.detach().double();delta=b-a;an=a.norm(dim=-1);bn=b.norm(dim=-1);dn=delta.norm(dim=-1);eps=1e-12
 out=dict(base_norm=describe(an),full_norm=describe(bn),delta_norm=describe(dn),relative_delta=describe(dn[an>eps]/an[an>eps]),
  state_cosine=describe((a*b).sum(-1)[(an>eps)&(bn>eps)]/(an*bn)[(an>eps)&(bn>eps)]),
  delta_base_cosine=describe((a*delta).sum(-1)[(an>eps)&(dn>eps)]/(an*dn)[(an>eps)&(dn>eps)]))
 if norm is not None:
  with torch.no_grad():out['post_RMSNorm_distance']=describe((norm(b.float()).double()-norm(a.float()).double()).norm(dim=-1))
 return out

def layer(full,off,d,norm=None):
 regions={r:vector(off[:,m.to(off.device)],full[:,m.to(full.device)],norm)for r,m in masks(d).items()if r in config.REGIONS}
 delta=(full-off)[0].double();body=d['option_body_ids'];means=[];candidate_ids=[]
 for i in range(len(d['candidate_ids'])):
  chosen=torch.tensor([v==i for v in body],device=delta.device)
  if bool(chosen.any()):means.append(delta[chosen].mean(0));candidate_ids.append(i)
 if len(means)>=2:
  x=torch.stack(means);gram=x@x.T;den=float(gram.diag().sum());num=float((x-x.mean(0)).square().sum())
  candidate=dict(candidate_ids=candidate_ids,gram=gram.tolist(),numerator=num,denominator=den,ratio=num/den if den>1e-20 else None,defined=den>1e-20)
 else:candidate=dict(candidate_ids=candidate_ids,ratio=None,defined=False)
 return dict(regions=regions,candidate_difference=candidate)

def branch_audit(state,parts,injected,entry,normalizer):
 gate=state['gate'];active=state['active'];counts=state['counts'];out=dict(injection=vector(entry[:,1:51],entry[:,1:51]+injected,normalizer),
  gate=describe(gate[active]),gate_std=float(gate[active].double().std(unbiased=False))if bool(active.any())else None,
  detail_norm=describe(parts['detail'].norm(dim=-1)[active]),relevance_norm=describe(parts['relevance'].norm(dim=-1)[active]),valid_counts=counts.tolist(),fusion=[])
 for info in state['fusion']:
  if info is None:out['fusion'].append(None);continue
  beta=info['beta'];prior=info['prior'];keep=active[len(out['fusion'])];bb=beta[:,:,keep].double()
  out['fusion'].append(dict(regions=info['regions'],prior=prior.tolist(),beta=beta.tolist(),scores=info['scores'].tolist(),entropy=describe(-(bb*bb.clamp_min(1e-300).log()).sum(0)),KL_to_prior=describe((bb*(bb.clamp_min(1e-300).log()-prior.double().log()[:,None,None])).sum(0))))
 if parts['projected_heads']is not None:
  x=parts['projected_heads'].double();gram=torch.einsum('nhjd,nkjd->nhkj',x,x)
  out['head_Ospace_gram']=gram.tolist();out['head_Ospace_norm']=x.norm(dim=-1).tolist()
 return out
