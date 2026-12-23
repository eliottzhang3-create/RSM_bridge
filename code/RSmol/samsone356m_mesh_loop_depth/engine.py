"""Actual inherited blocks, causal per-loop masks, true exits and source-specific paths."""
import importlib
import torch
from samsone356m_mesh_mmar_analysis.engine import Engine as Base,comparison_diagnostic
from samsone356m_mesh_mmar_analysis.metrics import decision
from samsone356m_mesh_second_loop.storage import decorate
from . import config
CORE=tuple(range(13,28));CODA=tuple(range(28,32))
def summary(v):
 v=v.detach().double().flatten()
 if not v.numel():return dict(n=0,mean=None,min=None,p05=None,median=None,p95=None,max=None)
 if not bool(torch.isfinite(v).all()):raise ValueError('nonfinite diagnostic')
 q=torch.quantile(v,torch.tensor([.05,.5,.95],device=v.device,dtype=torch.float64))
 return dict(n=v.numel(),mean=float(v.mean()),min=float(v.min()),p05=float(q[0]),median=float(q[1]),p95=float(q[2]),max=float(v.max()))
def ratio(a,b):
 out=torch.full_like(a.double(),float('nan'));valid=b.double()>1e-30;out[valid]=a.double()[valid]/b.double()[valid];return out
def cos(a,b):return ratio((a.double()*b.double()).sum(-1),a.double().norm(dim=-1)*b.double().norm(dim=-1)).clamp(-1,1)
def finite_summary(v):
 v=v.detach();valid=torch.isfinite(v);return dict(summary(v[valid]),missing=int((~valid).sum()))
class Engine(Base):
 def __init__(self,instance,variant):
  super().__init__(instance,'mesh');self.variant=variant;spec=config.MODELS[variant];self.loops=spec['loops'];self.slots=spec['slots']
  if type(self.core)is not importlib.import_module(spec['package']+'.recurrent').MeshDecoder or tuple(self.core.routers)!=tuple(spec['routers']):raise ValueError('wrong trained decoder/router inventory')
  self.selected_masks={}
 def masks(self,d):
  groups=d['fine_regions'];out={r:torch.tensor([v==r for v in groups],device=self.valid.device,dtype=torch.bool)for r in config.PRIMARY_REGIONS}
  out['readout']=torch.zeros(len(groups),device=self.valid.device,dtype=torch.bool);out['readout'][-1]=True
  base=d.get('base_regions',groups)
  out['option_body']=torch.tensor([v=='option_body'for v in base],device=self.valid.device,dtype=torch.bool)
  out['option_label']=torch.tensor([v=='option_label'for v in base],device=self.valid.device,dtype=torch.bool)
  for j in range(len(d['candidate_ids'])):out['candidate_'+str(j)+'_body']=torch.tensor([v==j for v in d['option_body_ids']],device=self.valid.device,dtype=torch.bool)
  return out
 def knockout(self,d,edge):
  masks=self.masks(d);query,keys=('options','audio')if edge=='OA'else('answer','options')
  n=len(d['fine_regions']);causal=torch.ones(n,n,device=self.valid.device,dtype=torch.bool).tril();blocked=masks[query][:,None]&masks[keys][None,:]&causal
  allowed=causal&~blocked
  if not bool(blocked.any())or not bool(allowed.any(-1).all()):raise ValueError('empty/disconnected knockout')
  mask=torch.zeros(1,1,n,n,device=self.valid.device,dtype=torch.float32);mask.masked_fill_(~allowed[None,None],-torch.inf)
  return mask,dict(query=query,key=keys,blocked_edges=int(blocked.sum()),all_heads=True,layers=list(range(14,29)))
 def core_blocks(self,h,mask=None):
  old=self.causal
  try:
   if mask is not None:self.causal=mask
   return self.blocks(h,CORE)
  finally:self.causal=old
 def normal(self,prefix):
  h=prefix*self.valid;values=[h];memory=torch.stack([h,*[torch.zeros_like(h)for _ in range(self.slots-1)]],1)
  pre=self.blocks(h,range(13));wp=self.route('write_pre',pre);rp=self.route('read_pre',pre);memory=self.write(memory,pre,wp)
  h=self.read(memory,rp)*self.valid;values.append(pre);writes=[wp];reads={'X1':rp};memories=[memory];queries=[];routers={'write_pre':wp,'read_pre':rp}
  for t in range(self.loops):
   entry=h;queries.append(entry);value=self.core_blocks(entry);w=self.route('write_'+str(t),entry);memory=self.write(memory,value,w)
   name='read_'+str(t)if t+1<self.loops else'read_final';r=self.route(name,entry);h=self.read(memory,r)*self.valid
   values.append(value);writes.append(w);memories.append(memory);routers['write_'+str(t)]=w;routers[name]=r
   reads['X'+str(t+2)if t+1<self.loops else'H'+str(self.loops)]=r
  return dict(values=values,writes=writes,reads=reads,memories=memories,queries=queries,routers=routers,full=h)
 def exits(self,state):
  rf=state['routers']['read_final'];readers={self.loops:rf}
  if self.loops==2:readers[1]=rf
  else:
   readers[2]=rf;self.start();readers[1]=self.route('read_final',state['queries'][1]);self.checked([],['read_final'],0)
  hs={i:self.read(state['memories'][i],readers[i])*self.valid for i in range(1,self.loops+1)};hs[self.loops]=state['full']
  state.update(exit_readers=readers,hs=hs);return state
 def record(self,z,row,d,order,exit,kind):
  result=decorate(decision(z,row,d['candidate_ids']),order)
  result['content_aligned_logits']=[result['candidate_logits'][order.index(j)]for j in range(len(order))]
  result['trajectory']=dict(branch_layers=list(CODA),final_norm_calls=1,full_sequence=True,cache_slots=0,logical_exit_blocks=17+15*exit,exit=exit,kind=kind)
  result['provenance']=dict(kind='computed');return result
 def recompute(self,state,d,edge,loops):
  mask,info=self.knockout(d,edge);first=min(loops);memory=state['memories'][first-1];entry=state['queries'][first-1];hs={};traces=[]
  for t in range(first,self.loops+1):
   self.start();value=self.core_blocks(entry,mask if t in loops else None)
   w=self.route('write_'+str(t-1),entry);memory=self.write(memory,value,w)
   name='read_'+str(t-1)if t<self.loops else'read_final';r=self.route(name,entry);h=self.read(memory,r)*self.valid
   self.checked(CORE,['write_'+str(t-1),name],0);traces.append(dict(loop=t,layers=list(CORE),routers=['write_'+str(t-1),name],masked=t in loops))
   if t<self.loops:
    self.start();rf=self.route('read_final',h);self.checked([],['read_final'],0);hs[t]=self.read(memory,rf)*self.valid
   else:hs[t]=h
   entry=h
  return hs,dict(mask=info,loops=list(loops),recomputed=traces)
 def path_states(self,state):
  if self.loops!=3:raise ValueError('source paths require three loops')
  u2=state['values'][3];w2=state['writes'][2];rf=state['exit_readers'][3];r3=state['reads']['X3'];entry=state['queries'][2]
  direct=(w2*rf).sum(-1)[:,:,None]*u2;via=(w2*r3).sum(-1)[:,:,None]*u2
  changed=entry-via;self.start();u3=self.core_blocks(changed);w3=self.route('write_2',changed);rf_changed=self.route('read_final',changed)
  self.checked(CORE,['write_2','read_final'],0);memory=self.write(state['memories'][2],u3,w3);damaged=self.read(memory,rf_changed)*self.valid
  both=damaged-(w2*rf_changed).sum(-1)[:,:,None]*u2
  return {'remove_U2_direct':state['full']-direct,'remove_U2_entry':damaged,'remove_U2_both':both},dict(
   direct='normal H3 minus normal read_final/U2 term; normal U3 unchanged',entry='subtract U2 source from X3, retain M2, recalculate Core3/write2/read_final',
   both='entry-damaged H3 minus U2 term using DAMAGED read_final',entry_removed_norm=summary(via.norm(dim=-1)),
   direct_removed_norm=summary(direct.norm(dim=-1)),changed_final_reader_distance=summary((rf_changed-rf).norm(dim=-1)))
 def geometry(self,state,d):
  selections=self.masks(d);route_stats={};source_stats={};exit_stats={};decomposition={};hs=state['hs'];values=state['values'];writes=state['writes']
  routers=dict(state['routers'],**{'exit_E'+str(i)+'_read':r for i,r in state['exit_readers'].items()})
  for name,w in routers.items():
   byregion={}
   for region,selected in selections.items():
    q=w[0,selected].double();n=q.shape[0]
    byregion[region]=dict(tokens=n,mean=q.mean(0).tolist()if n else None,variance=q.var(0,unbiased=False).tolist()if n else None,
     entropy=summary(-(q*q.clamp_min(1e-300).log()).sum(-1)),argmax_counts=torch.bincount(q.argmax(-1),minlength=self.slots).tolist()if n else[0]*self.slots)
   route_stats[name]=byregion
  reads=dict(state['reads'],**{'H'+str(i):r for i,r in state['exit_readers'].items()})
  for name,r in reads.items():
   until=int(name[1:])if name.startswith('H')else int(name[1:])-1;byregion={}
   for region,selected in selections.items():
    terms={};rawterms=[]
    for i,label in enumerate(['embedding','prelude',*('core'+str(j)for j in range(1,self.loops+1))]):
     if i>until+1:terms[label]=None;continue
     alpha=r[:,:,0]if i==0 else(r*writes[i-1]).sum(-1);value=values[i];term=alpha[:,:,None]*value;rawterms.append(term)
     def moments(v):
      v=v.detach().double().flatten();return [float(v.mean()),float(v.var(unbiased=False))]if v.numel()else[None,None]
     terms[label]=dict(alpha_mean_variance=moments(alpha[0,selected]),weighted_norm_mean_variance=moments(term[0,selected].double().norm(dim=-1)),raw_norm_mean_variance=moments(value[0,selected].double().norm(dim=-1)))
    byregion[region]=dict(tokens=int(selected.sum()),sources=terms)
   source_stats[name]=byregion
   expected=state['queries'][int(name[1:])-1]if name.startswith('X')else hs[int(name[1:])]
   source_stats[name]['reconstruction']=comparison_diagnostic(sum(rawterms),expected)
  norm=self.core.layers[28].input_layernorm
  for t in range(2,self.loops+1):
   delta=hs[t]-hs[t-1];byregion={}
   for region,selected in selections.items():
    a,b=hs[t-1][0,selected].double(),delta[0,selected].double();nf=norm(hs[t][:,selected])[0].double();ne=norm(hs[t-1][:,selected])[0].double()
    byregion[region]=dict(tokens=int(selected.sum()),delta_norm=summary(b.norm(dim=-1)),previous_norm=summary(a.norm(dim=-1)),
     relative_increment=finite_summary(ratio(b.norm(dim=-1),a.norm(dim=-1))),delta_previous_cosine=finite_summary(cos(b,a)),post_RMSNorm_distance=summary((nf-ne).norm(dim=-1)))
   exit_stats['E'+str(t-1)+'_to_E'+str(t)]=byregion
  if self.loops==3:
   r2,r3=state['exit_readers'][1],state['exit_readers'][2];u2=values[3]
   added=(writes[2]*r3).sum(-1)[:,:,None]*u2;reweighted=self.read(state['memories'][1],r3-r2);delta=hs[2]-hs[1]
   decomposition['identity']=comparison_diagnostic(delta,added+reweighted)
   for region,selected in selections.items():
    a,b,total=(v[0,selected].double()for v in(added,reweighted,delta));den=total.square().sum(-1)
    decomposition[region]=dict(added_norm=summary(a.norm(dim=-1)),reweighted_norm=summary(b.norm(dim=-1)),cosine=finite_summary(cos(a,b)),
     added_projection_on_total=finite_summary(ratio((a*total).sum(-1),den)),reweight_projection_on_total=finite_summary(ratio((b*total).sum(-1),den)))
  positions=sorted(set([0,51,len(d['fine_regions'])-1,*[i for i in d['candidate_body_ends']if i>=0]]));positions=[i for i in positions if i<len(d['fine_regions'])]
  pointwise={str(i):dict(token=d.get('token_text',['']*len(d['fine_regions']))[i],region=d['fine_regions'][i],routes={n:w[0,i].detach().cpu().tolist()for n,w in routers.items()})for i in positions}
  entries={}
  if self.loops==3:
   x,y=state['queries'][1:];entries=dict(cosine=finite_summary(cos(x,y)),relative_distance=finite_summary(ratio((y-x).double().norm(dim=-1),x.double().norm(dim=-1))))
  return dict(routers=route_stats,sources=source_stats,increments=exit_stats,second_exit_decomposition=decomposition,selected_positions=pointwise,entry_X2_X3=entries,
   region_positions={n:s.nonzero().flatten().cpu().tolist()for n,s in selections.items()},RMSNorm=dict(layer=29,eps=float(norm.variance_epsilon)))
 def collect(self,prefix,mask,row,d,order,shift=0,audio='correct',verify=False):
  self.prepare(prefix,mask);out={};audit=dict(validation={},mechanisms={});p1=audio=='correct'and shift==0 and self.variant!='r3_original';expected=config.names(self.variant,p1)
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   self.start();state=self.normal(prefix);trace=[*range(13),*CORE*self.loops]
   self.checked(trace,config.MODELS[self.variant]['routers'],0);audit['normal_trunk']=dict(layer_trace=trace,router_trace=list(config.MODELS[self.variant]['routers']),final_norm_calls=0,computed_once_per_input=True)
   self.exits(state);logits={}
   def emit(name,h,exit,kind):
    self.start();z=self.coda(h);self.checked(CODA,[],1);out[name]=self.record(z,row,d,order,exit,kind);logits[name]=z
   for i,h in state['hs'].items():emit('E'+str(i),h,i,'normal')
   last=self.loops;delta=state['hs'][last]-state['hs'][last-1];alpha=(state['writes'][last]*state['exit_readers'][last]).sum(-1)
   audit['validation']['last_increment_identity']=comparison_diagnostic(delta,alpha[:,:,None]*state['values'][last+1])
   audit['geometry']=self.geometry(state,d)
   if p1:
    specs=[('OA2',(2,),'OA'),('AO2',(2,),'AO')]+([('OA3',(3,),'OA'),('OA23',(2,3),'OA'),('AO3',(3,),'AO')]if last==3 else[])
    for label,loops,edge in specs:
     hs,details=self.recompute(state,d,edge,loops);audit['mechanisms']['KO_'+label]=details
     for exit in(range(2,4)if last==3 and label in('OA2','AO2')else[last]):emit('KO_'+label+'/E'+str(exit),hs[exit],exit,'attention')
    for region in config.DROP_REGIONS:
     selected=self.masks(d)[region];h=torch.where(selected[None,:,None],state['hs'][last-1],state['hs'][last]);emit('drop_last_'+region,h,last,'region')
    if last==3:
     paths,details=self.path_states(state);audit['mechanisms']['paths']=details
     for name,h in paths.items():emit(name,h,3,'path')
   if verify:
    actual=self.native_logits(prefix,mask);z=logits['E'+str(last)]
    audit['validation']['native_full']=dict(comparison_diagnostic(z,actual),argmax_equal=int(z.argmax())==int(actual.argmax()),candidate_argmax_equal=int(z[d['candidate_ids']].argmax())==int(actual[d['candidate_ids']].argmax()))
    # Native causal mask vs explicit no-op, true earlier exits and all-region recovery.
    old=self.causal;n=prefix.shape[1];explicit=torch.zeros(1,1,n,n,device=prefix.device);explicit.masked_fill_(torch.ones(n,n,device=prefix.device,dtype=torch.bool).triu(1)[None,None],-torch.inf)
    try:
     self.causal=explicit;self.start();control=self.exits(self.normal(prefix));zz=self.coda(control['full'])
    finally:self.causal=old
    audit['validation']['explicit_causal_noop']=dict(comparison_diagnostic(zz,z),argmax_equal=int(zz.argmax())==int(z.argmax()),candidate_argmax_equal=int(zz[d['candidate_ids']].argmax())==int(z[d['candidate_ids']].argmax()))
    # Sum-of-source identity already saved for every read. Endpoint recovery is an exact assignment.
    self.start();restored=torch.where(torch.ones_like(self.valid,dtype=torch.bool),state['hs'][last],state['hs'][last-1]);zz=self.coda(restored);self.checked(CODA,[],1)
    audit['validation']['all_state_restoration']=dict(comparison_diagnostic(zz,z),argmax_equal=int(zz.argmax())==int(z.argmax()))
  self.unchanged_objects()
  if set(out)!=set(expected):raise ValueError('decision inventory incomplete')
  return out,audit
