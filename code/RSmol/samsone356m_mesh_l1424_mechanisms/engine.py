"""Exact native/MeSH trajectories and same-checkpoint residual interventions."""
from collections import Counter
import torch
from samsone356m_mesh_mmar_analysis.engine import Engine as Base,comparison_diagnostic
from samsone356m_mesh_mmar_analysis.metrics import decision
from samsone356m_mesh_second_loop.storage import decorate
from . import config

class Engine(Base):
 def __init__(self,instance,variant):
  super().__init__(instance,'mesh' if variant=='mesh' else 'baseline');self.variant=variant
 def select(self,d,region):
  groups=d['fine_regions']
  names={'sep':('sep1','sep2','format'),'options_answer':('options','answer'),
   'other':('audio','question','sep1','sep2','format'),'all':tuple(config.REGIONS),'readout':()}.get(region,(region,))
  mask=torch.tensor([r in names for r in groups],device=self.valid.device)
  if region=='readout':mask[-1]=True
  return mask
 def patch(self,base,donor,mask,normmatch=False):
  if base.shape!=donor.shape or base.shape[1]!=len(mask):raise ValueError('patch shape mismatch')
  value=donor
  if normmatch:
   bn=base.norm(dim=-1,keepdim=True);dn=donor.norm(dim=-1,keepdim=True)
   value=donor*(bn/dn.clamp_min(1e-30))
  return torch.where(mask[None,:,None],value,base)
 def attention_mask(self,d,query,keys):
  n=len(d['fine_regions']);causal=torch.ones(n,n,dtype=torch.bool,device=self.valid.device).tril()
  qm=self.select(d,query);km=torch.zeros(n,dtype=torch.bool,device=self.valid.device)
  for k in keys:km|=self.select(d,k)
  edges=qm[:,None]&km[None,:]&causal;allowed=causal&~edges
  if not bool(edges.any()) or not bool(allowed.any(-1).all()):raise ValueError('empty/noncausal knockout')
  mask=torch.zeros(1,1,n,n,dtype=torch.float32,device=self.valid.device);mask.masked_fill_(~allowed[None,None],-torch.inf)
  return mask,dict(query=query,keys=list(keys),blocked_edges=int(edges.sum()),all_heads=True)
 def run_blocks(self,h,indices,masks=None,patches=None,capture=False):
  states={};original=self.causal
  try:
   for i in indices:
    self.causal=masks.get(i,original) if masks else original
    h=self.blocks(h,[i])
    if patches and i+1 in patches:
     donor,selected,norm=patches[i+1];h=self.patch(h,donor,selected,norm)
    if capture:states[i+1]=h
  finally:self.causal=original
  return h,states
 def boundary(self,prefix):
  h=prefix*self.valid;memory=torch.stack([h,*[torch.zeros_like(h) for _ in range(4)]],1)
  h=self.blocks(h,range(13));wp=self.route('write_pre',h);rp=self.route('read_pre',h)
  memory=self.write(memory,h,wp);q0=self.read(memory,rp)*self.valid
  v0=self.blocks(q0,config.CORE);w0=self.route('write_0',q0);r0=self.route('read_0',q0)
  memory=self.write(memory,v0,w0);q2=self.read(memory,r0)*self.valid
  w=self.route('write_1',q2);r=self.route('read_final',q2)
  return dict(memory=memory,query=q2,write=w,read=r,early=self.read(memory,r)*self.valid,
   routers=torch.stack([wp[0],rp[0],w0[0],r0[0],w[0],r[0]]))
 def read_value(self,b,value):return self.read(self.write(b['memory'],value,b['write']),b['read'])*self.valid
 def head(self,h):return self.lm.lm_head((self.core.norm(h)*self.valid)[:,-1])[0]
 def coda(self,h,start=24,masks=None,capture=False):
  h,states=self.run_blocks(h,range(start,32),masks,capture=capture)
  return self.head(h),states
 def clean(self,prefix,mask,capture=False):
  self.prepare(prefix,mask);self.start();b=self.boundary(prefix)
  self.checked([*range(13),*config.CORE],config.ROUTERS,0)
  self.start();v,states=self.run_blocks(b['query'],config.CORE,capture=capture)
  self.checked(config.CORE,[],0);h=self.read_value(b,v)
  return dict(b=b,value=v,core_states=states,full=h,early=b['early'])
 def simple(self,prefix,mask,row,d,order=None,verify=False):
  order=order or list(range(len(row['choices'])));self.prepare(prefix,mask);result={};validation={}
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   if self.variant=='baseline':
    self.start();h=self.blocks(prefix,range(32));z=self.head(h);self.checked(range(32),[],1)
    result['native']=self.record(z,row,d,order,list(range(32)),[],None)
   else:
    state=self.clean(prefix,mask)
    for exit in ('full','early'):
     self.start();z,_=self.coda(state[exit]);self.checked(config.CODA,[],1)
     result[exit]=self.record(z,row,d,order,list(config.CODA),[],dict(effective_layers=43 if exit=='full' else 32))
    validation['delta_identity']=comparison_diagnostic(state['full']-state['early'],
     (state['b']['write']*state['b']['read']).sum(-1)[:,:,None]*state['value'])
   if verify:
    actual=self.native_logits(prefix,mask);saved=result['full' if self.variant=='mesh' else 'native']
    native_z=z if self.variant=='baseline' else self.coda(state['full'])[0]
    validation['native_full']=dict(comparison_diagnostic(native_z,actual),argmax_equal=int(native_z.argmax())==int(actual.argmax()))
  self.unchanged_objects();return result,validation
 def snapshot(self,prefix,mask):
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   state=self.clean(prefix,mask)
  return {k:state[k] for k in ('full','early')}
 def record(self,z,row,d,order,layers,routers,meta):
  v=decorate(decision(z,row,d['candidate_ids']),order)
  v['content_aligned_logits']=[v['candidate_logits'][order.index(j)] for j in range(len(order))]
  v['trajectory']=dict(branch_layers=list(layers),router_trace=list(routers),final_norm_calls=1,
    full_sequence=True,cache_slots=0,**(meta or {}))
  return v
 def panel(self,task,prefix,mask,row,d,silent=None,other=None,verify=False):
  if self.variant!='mesh':raise ValueError('mechanism panels require MeSH')
  _,panel=config.TASKS[task];out={};audit={};arrays={};logits={};coda_states={};order=list(range(len(row['choices'])))
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   state=self.clean(prefix,mask,capture=panel=='path');b=state['b'];hf=state['full'];he=state['early']
   def emit(name,h,start=24,masks=None,meta=None):
    if panel=='sep':
     sel=self.select(d,'sep');norm=self.core.layers[24].input_layernorm
     u=h[0,sel].double();v=hf[0,sel].double();un=norm(h)[0,sel].double();vn=norm(hf)[0,sel].double()
     cosine=lambda a,b:(a*b).sum(-1)/(a.norm(dim=-1)*b.norm(dim=-1)).clamp_min(1e-300)
     audit.setdefault('sep_interventions',{})[name]=dict(positions=sel.nonzero().flatten().cpu().tolist(),
      residual_norm=u.norm(dim=-1).cpu().tolist(),increment_norm=(h-he)[0,sel].double().norm(dim=-1).cpu().tolist(),
      residual_cosine_to_full=cosine(u,v).cpu().tolist(),post_RMSNorm_cosine_to_full=cosine(un,vn).cpu().tolist())
    capture=panel=='coda' and name in ('full','early','damaged')
    self.start();z,states=self.coda(h,start,masks,capture=capture);layers=list(range(start,32));self.checked(layers,[],1)
    if capture:coda_states[name]={24:h,**states}
    out[name]=self.record(z,row,d,order,layers,[],meta);logits[name]=z;return z
   full_z=emit('full',hf);early_z=emit('early',he)
   audit['delta_identity']=comparison_diagnostic(hf-he,(b['write']*b['read']).sum(-1)[:,:,None]*state['value'])
   if verify:
    actual=self.native_logits(prefix,mask);audit['native_full']=dict(comparison_diagnostic(full_z,actual),argmax_equal=int(full_z.argmax())==int(actual.argmax()))
    audit['endpoints']={}
    for name,h,z in [('early',he,early_z),('full',he+(hf-he),full_z)]:
     value=self.coda(h)[0];audit['endpoints'][name]=dict(comparison_diagnostic(value,z),argmax_equal=int(value.argmax())==int(z.argmax()))
    explicit=torch.zeros(1,1,prefix.shape[1],prefix.shape[1],device=prefix.device)
    explicit.masked_fill_(torch.ones(prefix.shape[1],prefix.shape[1],device=prefix.device,dtype=torch.bool).triu(1)[None,None],-torch.inf)
    v,_=self.run_blocks(b['query'],config.CORE,{i:explicit for i in config.CORE})
    zz=self.coda(self.read_value(b,v))[0];audit['explicit_causal_control']=dict(comparison_diagnostic(zz,full_z),argmax_equal=int(zz.argmax())==int(full_z.argmax()))
   if panel=='sep':
    self.sep_panel(state,d,emit,audit,arrays,silent,other)
   else:
    oa,info=self.attention_mask(d,*config.ATTN['options_audio']);self.start()
    vk,kstates=self.run_blocks(b['query'],config.CORE,{i:oa for i in config.CORE},capture=panel=='path')
    self.checked(config.CORE,[],0);hk=self.read_value(b,vk);emit('damaged',hk);audit['damage_mask']=info
    if panel=='path':self.path_panel(state,vk,kstates,hk,d,oa,emit,audit)
    elif panel=='coda':self.coda_panel(state,hk,d,emit,audit,coda_states)
    else:raise ValueError('unknown panel')
   controls={'sep':{'self_sep2':'full','cross_sep1':'full'},
    'path':{'self_end':'damaged','restore_end_all':'full'},
    'coda':{'self_coda':'damaged','all_coda_L28':'full','early_readout_L32':'full','damaged_readout_L32':'full'}}[panel]
   if panel=='sep' and not bool(self.select(d,'format').any()):controls['drop_format']='full'
   audit['controls']={n:dict(comparison_diagnostic(logits[n],logits[ref]),reference=ref,
    argmax_equal=int(logits[n].argmax())==int(logits[ref].argmax())) for n,ref in controls.items()}
  if set(out)!=set(config.inventory(task,row)):raise ValueError('condition inventory differs: '+repr(set(out)^set(config.inventory(task,row))))
  self.unchanged_objects()
  return out,dict(validation=audit,regions=self.geometry(state,d)),arrays
 def geometry(self,state,d):
  delta=state['full']-state['early'];overlap=(state['b']['write']*state['b']['read']).sum(-1);out={}
  for region in (*config.REGIONS,'sep'):
   selected=self.select(d,region);n=int(selected.sum())
   if not n:out[region]=dict(tokens=0);continue
   dv=delta[:,selected].double();ev=state['early'][:,selected].double()
   out[region]=dict(tokens=n,delta_l2=float(dv.norm()),early_l2=float(ev.norm()),relative_l2=float(dv.norm()/ev.norm().clamp_min(1e-300)),
    mean_overlap=float(overlap[:,selected].double().mean()),router_mean=state['b']['routers'][:,selected].double().mean(1).cpu().tolist())
  return out
 def sep_panel(self,state,d,emit,audit,arrays,silent,other):
  if silent is None or other is None:raise ValueError('SEP panel requires silent and donor trajectories')
  hf,he=state['full'],state['early'];delta=hf-he
  for r in ('audio','question','options','answer','sep','sep1','sep2','format'):emit('drop_'+r,self.patch(hf,he,self.select(d,r)))
  for edge,(qr,kr) in config.ATTN.items():
   mask,info=self.attention_mask(d,qr,kr);self.start()
   value,_=self.run_blocks(state['b']['query'],config.CORE,{i:mask for i in config.CORE});self.checked(config.CORE,[],0)
   emit('attn_'+edge,self.read_value(state['b'],value));audit['attn_'+edge]=info
  for name,pair in [('silence',silent),('other',other)]:
   donor=pair['full']-pair['early']
   for norm in ('raw','matched'):
    replacement=donor if norm=='raw' else donor*(delta.norm(dim=-1,keepdim=True)/donor.norm(dim=-1,keepdim=True).clamp_min(1e-30))
    h=torch.where(self.select(d,'sep2')[None,:,None],he+replacement,hf)
    emit('sep2_'+name+'_'+norm,h)
  for r in ('sep1','sep2'):
   selected=self.select(d,r)
   for lam in config.LAMBDAS:emit(f'{r}_scale_{lam:g}',torch.where(selected[None,:,None],he+lam*delta,hf))
  emit('self_sep2',self.patch(hf,hf,self.select(d,'sep2')))
  emit('cross_sep1',torch.where(self.select(d,'sep1')[None,:,None],he+(other['full']-other['early']),hf))
  # Full vectors only for SEP/format: enough for direction, scale, donor and RMSNorm audits.
  selected=self.select(d,'sep');positions=selected.nonzero().flatten()
  arrays.update(positions=positions.cpu().numpy(),
    region_codes=torch.tensor([('sep1','sep2','format').index(d['fine_regions'][int(i)]) for i in positions],dtype=torch.int64).numpy())
  norm=self.core.layers[24].input_layernorm
  for name,pair in [('correct',state),('silence',silent),('other',other)]:
   for side in ('early','full'):
    value=pair[side][:,selected]
    arrays[name+'_'+side]=value[0].cpu().numpy()
    arrays[name+'_'+side+'_normed']=norm(value)[0].cpu().numpy()
   value=(pair['full']-pair['early'])[:,selected]
   arrays[name+'_delta']=value[0].cpu().numpy();arrays[name+'_unit_delta']=(value/value.norm(dim=-1,keepdim=True).clamp_min(1e-30))[0].cpu().numpy()
  audit['sep1_cross_audio']=comparison_diagnostic(delta[:,0],(other['full']-other['early'])[:,0])
  audit['normalization']=dict(location='Coda L25 input RMSNorm',eps=norm.variance_epsilon,format_tokens=int(self.select(d,'format').sum()),donor_matching='increment_norm_per_token_not_total_state')
 def path_panel(self,state,vk,kstates,hk,d,oa,emit,audit):
  b=state['b'];vn=state['value']
  for r in ('options','answer','options_answer','other','audio','question','sep1','sep2','format','all'):
   emit('restore_end_'+r,self.read_value(b,self.patch(vk,vn,self.select(d,r))),meta=dict(patch='Core_output_before_write',region=r))
  emit('self_end',self.read_value(b,self.patch(vk,vk,self.select(d,'all'))))
  ao,info=self.attention_mask(d,*config.ATTN['answer_options']);late=list(range(18,24))
  for blocked in (False,True):
   masks={i:oa for i in config.CORE}
   if blocked:
    # Union of forbidden edges, never replace OA by AO.
    for i in late:masks[i]=torch.minimum(oa,ao)
   if blocked:
    self.start();v,_=self.run_blocks(kstates[18],late,masks);self.checked(late,[],0)
    emit('damaged_late_AO',self.read_value(b,v))
   for norm in (False,True):
    restored=self.patch(kstates[18],state['core_states'][18],self.select(d,'options'),norm)
    self.start();v,_=self.run_blocks(restored,late,masks);self.checked(late,[],0)
    name='restore_mid_options'+('_normmatched' if norm else '')+('_late_AO' if blocked else '')
    emit(name,self.read_value(b,v),meta=dict(patch_after_layer=18,normmatched=norm,late_AO=blocked))
  self.start();v,_=self.run_blocks(state['core_states'][18],late,{i:ao for i in late});self.checked(late,[],0)
  emit('normal_late_AO',self.read_value(b,v));audit['late_AO']=dict(info,layers=list(range(19,25)),OA_remains_blocked_in_damaged_branches=True)
 def coda_panel(self,state,hk,d,emit,audit,coda_states):
  normal=coda_states['full'];bases={};geometry={}
  for base,h in [('early',state['early']),('damaged',hk)]:
   trajectory=coda_states[base];bases[base]=trajectory
   geometry[base]={}
   for layer in range(24,33):
    emit(f'{base}_readout_L{layer}',self.patch(trajectory[layer],normal[layer],self.select(d,'readout')),start=layer,
      meta=dict(patch_after_layer=layer,patch_region='readout',base=base))
    a=normal[layer][0,-1].double();b=trajectory[layer][0,-1].double()
    geometry[base][str(layer)]=dict(readout_delta_norm=float((a-b).norm()),normal_norm=float(a.norm()),base_norm=float(b.norm()),cosine=float(torch.dot(a,b)/(a.norm()*b.norm()).clamp_min(1e-300)))
   for layer in (24,28):
    for r in ('options','answer','sep2'):emit(f'{base}_{r}_L{layer}',self.patch(trajectory[layer],normal[layer],self.select(d,r)),start=layer,
      meta=dict(patch_after_layer=layer,patch_region=r,base=base))
  edge,info=self.attention_mask(d,'answer',('audio','options','sep2'))
  for name,indices in [('25_28',range(24,28)),('29_32',range(28,32))]:
   for base in ('early','full'):emit(f'block_{name}_{base}',state[base],masks={i:edge for i in indices})
  emit('self_coda',self.patch(bases['damaged'][28],bases['damaged'][28],self.select(d,'all')),start=28)
  emit('all_coda_L28',self.patch(bases['damaged'][28],normal[28],self.select(d,'all')),start=28)
  audit['layer_geometry']=geometry;audit['coda_block_mask']=info
