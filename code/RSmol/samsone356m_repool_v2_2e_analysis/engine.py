"""Exact shared first pass, native Core2/Coda, layer capture and state restoration."""
import torch
from samsone356m_internal_common.engine import Engine as Parent,CORE,CODA,record
from samsone356m_mesh_mmar_analysis.engine import comparison_diagnostic
from . import branch,geometry,config,additions
from .frontend import native_context

class Engine(Parent):
 def __init__(self,instance,variant):
  super().__init__(instance);self.variant=variant;self.module=self.core.repool;self.instance_projector=instance.model.projector
  spec=config.registration(variant)
  import importlib
  if type(self.core)is not importlib.import_module(spec['package']+'.recurrent').MeshDecoder:raise ValueError('wrong exact decoder class')
 def run_layers(self,h,indices,mask=None,capture=False):
  original=self.causal;states={}
  try:
   if mask is not None:self.causal=mask
   for i in indices:
    h=self.blocks(h,[i])
    if capture and i+1 in config.LAYERS:states[i+1]=h
  finally:self.causal=original
  return h,states
 def read_value(self,state,value):return self.read(self.write(state['m1'],value,state['w1']),state['rf'])*self.valid
 def finish(self,state,value):
  h=self.read_value(state,value);raw,_=self.run_layers(h,CODA);normed=self.core.norm(raw)*self.valid
  return self.lm.lm_head(normed[:,-1])[0],h,raw,normed
 def second_branch(self,state,delta,mask=None,capture=False):
  entry=state['x2']+delta;value,states=self.run_layers(entry,CORE,mask,capture);z,h,raw,normed=self.finish(state,value)
  return dict(logits=z,input=entry,value=value,states=states,read=h,raw=raw,normed=normed)
 def early_branch(self,state):return self.coda(state['early'])
 def freeze(self,state,full,off):
  arrays={k:state[k]for k in ('m1','x2','u1','w1','rf','early')}
  for name,out in [('Full',full),('Off',off)]:
   for l,h in out['states'].items():arrays[f'{name}_L{l}']=h
  return arrays
 def thaw(self,arrays):return {k:arrays[k]for k in ('m1','x2','u1','w1','rf','early')}

 def collect(self,prefix,mask,row,d,query,context,donor_context,query_donor,order,shift,verify=False,panel='main'):
  results={};audit={'validation':{}};compact={};cache=None
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   self.prepare(prefix,mask);self.start();state=self.first(prefix);audit['first_trace']=self.checked([*range(13),*CORE],config.ROUTERS,0)
   native=native_context(context,query,len(d['fine_regions']),prefix.device);regions=native['query_regions'][0]
   queries=branch.extract_queries(self.module,state['u1'][0],regions)
   target={k:v.to(prefix.device)for k,v in context.items()};donor={k:v.to(prefix.device)for k,v in donor_context.items()}
   normal=branch.retrieve(self.module,queries,target,self.variant);ndelta,parts=branch.compose(self.module,normal,self.variant)
   self.start();early=self.early_branch(state);self.checked(CODA,[],1)
   self.start();full=self.second_branch(state,branch.scatter(state['x2'],ndelta),capture=shift==0);self.checked([*CORE,*CODA],[],1)
   self.start();off=self.second_branch(state,torch.zeros_like(prefix),capture=shift==0);self.checked([*CORE,*CODA],[],1)
   for name,z in [('Early',early),('Full',full['logits']),('RePool-Off',off['logits'])]:results[name]=record(z,row,d,order,name,CODA if name=='Early'else[*CORE,*CODA],32 if name=='Early'else 47)
   donor_state=branch.retrieve(self.module,queries,donor,self.variant);ddelta,_=branch.compose(self.module,donor_state,self.variant)
   changes={'RePool-Donor':ddelta}
   if panel=='main':
    cc=dict(target,raw=branch.coarse(target['raw'],target['valid']));coarse=branch.retrieve(self.module,queries,cc,self.variant);cdelta,_=branch.compose(self.module,coarse,self.variant)
    changes['RePool-Coarse']=cdelta;audit['coarse_gate_parity']=comparison_diagnostic(coarse['gate'],normal['gate'])
   if query_donor is not None:
    qp,qm,qd,qq=query_donor;self.prepare(qp,qm);self.start();qs=self.first(qp);audit['query_donor_trace']=self.checked([*range(13),*CORE],config.ROUTERS,0)
    qr=native_context(context,qq,len(qd['fine_regions']),prefix.device)['query_regions'][0]
    donated=branch.extract_queries(self.module,qs['u1'][0],qr)
    if set(donated)!=set(queries):raise ValueError('donor Query must preserve region prior support')
    self.prepare(prefix,mask)
    qstate=branch.retrieve(self.module,donated,target,self.variant);changes['Query-Donor']=branch.compose(self.module,qstate,self.variant)[0]
   option_count=sum(r>=0 for r in queries)
   names=config.main_conditions(self.variant,shift,query_donor is not None,option_count,panel)
   for name in names:
    if name in results:continue
    if name in ('Full-KO-OA2','Off-KO-OA2'):
     attn,info=self.knockout(d,'options','audio');delta=ndelta if name.startswith('Full-')else torch.zeros_like(ndelta);audit['OA2_mask']=info
    else:
     attn=None
     if name in changes:delta=changes[name]
     else:
      if name.startswith(('Option-','Time-')):delta,di=additions.run(self.module,normal,name,row['id'],ndelta)
      else:delta,di=branch.intervention(self.module,normal,self.variant,name,row['id'],ndelta)
      di['entry_geometry']=geometry.vector(state['x2'][:,1:51],state['x2'][:,1:51]+delta,self.core.layers[13].input_layernorm)
      audit.setdefault('interventions',{})[name]=di
    self.start();out=self.second_branch(state,branch.scatter(state['x2'],delta),attn);self.checked([*CORE,*CODA],[],1)
    results[name]=record(out['logits'],row,d,order,name,[*CORE,*CODA],47)
    if name.startswith('Option-Joint-'):
     audit['validation'][name]=dict(comparison_diagnostic(full['logits'],out['logits']),candidate_argmax_equal=int(full['logits'][d['candidate_ids']].argmax())==int(out['logits'][d['candidate_ids']].argmax()))
   if self.variant=='v2a':
    audit['fusion_content_alignment']=additions.fusion_diagnostics(normal,regions,order)
   if shift==0:
    gm=geometry.masks(d);audit['branch']=geometry.branch_audit(normal,parts,ndelta,state['x2'],self.core.layers[13].input_layernorm)
    audit['layers']={}
    for name,ff,oo,norm in [('Core2-L14-input',full['input'],off['input'],self.core.layers[13].input_layernorm),
      *[(f'L{l}',full['states'][l],off['states'][l],self.core.layers[l].input_layernorm)for l in config.LAYERS],
      ('FinalRead',full['read'],off['read'],self.core.layers[28].input_layernorm),('L32-preNorm',full['raw'],off['raw'],self.core.norm),('FinalNorm',full['normed'],off['normed'],None)]:
     audit['layers'][name]=geometry.layer(ff,oo,d,norm)
    alpha=(state['w1']*state['rf']).sum(-1)
    audit['read_overlap']={r:geometry.describe(alpha[:,m.to(alpha.device)])for r,m in gm.items()}
    audit['validation']['RePool_effect_identity']=comparison_diagnostic(full['read']-off['read'],alpha[:,:,None]*(full['value']-off['value']))
    compact.update(router_probabilities=torch.stack(list(state['routers'].values()))[:,0],window_gate=normal['gate'],weights=normal['weights'],injection_norm=ndelta.norm(dim=-1),valid_counts=normal['counts'])
    if self.variant=='v2a':
     audit['projector_output_offsets']=additions.projector_outputs(self.module,self.instance_projector,normal,parts)
     audit['option_joint_all']={}
     for s in range(1,option_count):
      jw,ja=additions.option_weights(normal,s,True);jd,_=branch.compose(self.module,normal,'v2a',weights=jw,gate=normal['gate'])
      audit['option_joint_all'][str(s)]=dict(attention=ja,delta=comparison_diagnostic(ndelta,jd))
    cache=self.freeze(state,full,off)if panel=='main'else None
   if verify:
    actual=self.module(state['u1'],state['x2'],native['audio_raw'],native['audio_valid_frames'],native['audio_average'],native['audio_assignment'],native['audio_positions'],native['query_regions'])[0]
    audit['validation']['native_residual']=comparison_diagnostic(branch.scatter(state['x2'],ndelta),actual)
    self.start();audit['validation']['native_full']=self.reference_check(full['logits'],prefix,mask,d['candidate_ids'],**native);self.checked([*range(13),*CORE,*CORE,*CODA],config.ROUTERS,1)
  if list(results)!=names and set(results)!=set(names):raise ValueError('main condition inventory')
  self.unchanged_objects();return results,audit,compact,cache

 def restore(self,prefix,mask,row,d,arrays,context,query,verify=False):
  state=self.thaw(arrays);out={};audit={'validation':{}};order=list(range(len(row['choices'])));masks=geometry.masks(d)
  with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
   self.prepare(prefix,mask)
   def emit(name,value,start=28):
    self.start();value,_=self.run_layers(value,range(start,28));z,*_=self.finish(state,value)
    self.checked([*range(start,28),*CODA],[],1);out[name]=record(z,row,d,order,name,[*range(start,28),*CODA],47)
   emit('Full',arrays['Full_L28']);emit('RePool-Off',arrays['Off_L28'])
   def patch(base,replacement,region):return torch.where(masks[region].to(base.device)[None,:,None],replacement,base)
   for l in config.LAYERS:
    for region in ('audio','option_body','answer','all'):emit(f'Restore-L{l}-{region}',patch(arrays[f'Off_L{l}'],arrays[f'Full_L{l}'],region),l)
   for l in (22,28):emit(f'Restore-L{l}-options_answer',patch(arrays[f'Off_L{l}'],arrays[f'Full_L{l}'],'options_answer'),l)
   for region in ('audio','option_body','answer'):emit(f'Reverse-L22-{region}',patch(arrays['Full_L22'],arrays['Off_L22'],region),22)
   emit('Self-L18',arrays['Off_L18'],18)
   if self.variant=='v2c':
    nc=native_context(context,query,len(d['fine_regions']),prefix.device);queries=branch.extract_queries(self.module,state['u1'][0],nc['query_regions'][0]);normal=branch.retrieve(self.module,queries,{k:v.to(prefix.device)for k,v in context.items()},self.variant);normal_delta=branch.compose(self.module,normal,self.variant)[0]
    for name in config.restore_conditions('v2c'):
     if not name.startswith('Shuffle-'):continue
     delta,di=branch.intervention(self.module,normal,self.variant,name,row['id'],normal_delta);self.start();value,_=self.run_layers(state['x2']+branch.scatter(state['x2'],delta),CORE);self.checked(CORE,[],0);emit(name,value);audit.setdefault('interventions',{})[name]=di
   for name,reference in [('Self-L18','RePool-Off'),*[(f'Restore-L{l}-all','Full')for l in config.LAYERS]]:
    a=torch.tensor(out[name]['candidate_logits']);b=torch.tensor(out[reference]['candidate_logits']);audit['validation'][name]=dict(comparison_diagnostic(a,b),candidate_argmax_equal=int(a.argmax())==int(b.argmax()))
   if verify:
    native=native_context(context,query,len(d['fine_regions']),prefix.device);self.start();nativez=self.lm(inputs_embeds=prefix,attention_mask=mask,use_cache=False,logits_to_keep=1,**native).logits[0,-1];self.checked([*range(13),*CORE,*CORE,*CODA],config.ROUTERS,1)
    audit['validation']['native_full']=dict(comparison_diagnostic(torch.tensor(out['Full']['candidate_logits'],device=prefix.device),nativez[d['candidate_ids']]),candidate_argmax_equal=int(nativez[d['candidate_ids']].argmax())==out['Full']['predicted_slot'])
  self.unchanged_objects();return out,audit
