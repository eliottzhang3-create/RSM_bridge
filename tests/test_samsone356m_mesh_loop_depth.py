"""Real tiny32-layer R2/R3, actual BPE/WAV and explicit CPU fixtures; no remote assets."""
import contextlib,copy,importlib,io,json,subprocess,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from samsone356m_mesh_loop_depth import config,data,engine,frontend,reference,storage,preflight,submit,worker,pack

def tiny(model='r3_permute',backend='sdpa',public=False):
 if public:
  from test_samsone356m_adqa_eval import native_public
  obj=native_public('original')
 else:
  from test_samsone356m_eval import instance
  obj=instance(backend)
 lm=obj.model.text_model.model;lm.config.use_cache=False;lm.generation_config.use_cache=False;lm.config.max_position_embeddings=8192;lm.set_attn_implementation(backend)
 importlib.import_module(config.MODELS[model]['package']+'.recurrent').install(lm)
 with torch.no_grad():
  for r in lm.model.routers.values():r.weight.normal_(0,.13);r.bias.normal_(0,.2)
 obj.model.eval().requires_grad_(False);return obj,engine.Engine(obj,model)
def inputs():
 g=['sep1','audio','audio','sep2','question','options','options','answer','format','answer','answer']
 d=dict(candidate_ids=[3,4,5,6],fine_regions=g,base_regions=['sep','audio','audio','sep','question','option_label','option_body','answer_cue','separator','answer_cue','separator'],
  option_body_ids=[-1]*6+[1]+[-1]*4,option_label_ids=[-1]*5+[0]+[-1]*5,candidate_body_ends=[-1,6,-1,-1],token_text=['token']*11)
 return torch.randn(1,11,16),torch.ones(1,11,dtype=torch.long),dict(row_index=0,id='fixture',choices=['one','two','three','four'],gold_slot=1),d
def independent(e,p,m,edge=None,loops=(),changed_entry=None,omit_direct=False):
 """List slots and direct Linear softmax, independent of the Engine memory/branch helpers."""
 e.prepare(p,m);slots=[p,*[torch.zeros_like(p)for _ in range(e.slots-1)]];h=e.blocks(p,range(13));entries=[];mems=[];values=[];writers=[]
 def weights(name,q):return e.core.routers[name](q).float().softmax(-1)
 def write(value,w):
  nonlocal slots
  slots=[v+w[:,:,b:b+1]*value for b,v in enumerate(slots)]
 def read(r):return sum(r[:,:,b:b+1]*v for b,v in enumerate(slots))
 write(h,weights('write_pre',h));h=read(weights('read_pre',h));mems.append(slots)
 for t in range(1,e.loops+1):
  if t==3 and changed_entry is not None:h=changed_entry
  entry=h;entries.append(entry);original=e.causal
  if t in loops:
   n=p.shape[1];allow=torch.ones(n,n,dtype=torch.bool).tril();g=inputs()[3]['fine_regions'];q,k=('options','audio')if edge=='OA'else('answer','options')
   for i in range(n):
    for j in range(i+1):
     if g[i]==q and g[j]==k:allow[i,j]=False
   e.causal=torch.zeros(1,1,n,n).masked_fill(~allow[None,None],-torch.inf)
  value=e.blocks(entry,range(13,28));e.causal=original;w=weights('write_'+str(t-1),entry);write(value,w);values.append(value);writers.append(w);mems.append(slots)
  h=read(weights('read_'+str(t-1)if t<e.loops else'read_final',entry))
 hs=[]
 for t in range(1,e.loops+1):
  q=entries[t]if t<e.loops else entries[-1];r=weights('read_final',q);hs.append(sum(r[:,:,b:b+1]*v for b,v in enumerate(mems[t])))
 return hs,entries,values,writers
class Numerics(unittest.TestCase):
 def test_native_full_and_independent_exits_all_models_eager_sdpa(self):
  for model in config.MODELS:
   for backend in('eager','sdpa'):
    torch.manual_seed(121);obj,e=tiny(model,backend);p,m,row,d=inputs();before={n:t.clone()for n,t in obj.model.state_dict().items()}
    out,audit=e.collect(p,m,row,d,list(range(4)),audio='silence',verify=True)
    self.assertEqual(audit['validation']['native_full']['max_abs'],0)
    with torch.inference_mode():
     hs,_,_,_=independent(e,p,m)
     for i,h in enumerate(hs,1):torch.testing.assert_close(torch.tensor(out['E'+str(i)]['candidate_logits']),e.coda(h)[d['candidate_ids']],atol=2e-6,rtol=2e-5)
    self.assertEqual(len(audit['normal_trunk']['layer_trace']),13+15*e.loops)
    self.assertTrue(all(torch.equal(t,obj.model.state_dict()[n])for n,t in before.items()));self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in obj.model.modules()))
 def test_second_exit_reweight_and_last_increment_identities(self):
  _,e=tiny();p,m,row,d=inputs()
  with e.observed(),torch.inference_mode():
   e.prepare(p,m);e.start();state=e.exits(e.normal(p));r1,r2=state['exit_readers'][1],state['exit_readers'][2]
   added=(state['writes'][2]*r2).sum(-1)[:,:,None]*state['values'][3];old=e.read(state['memories'][1],r2-r1)
   torch.testing.assert_close(state['hs'][2]-state['hs'][1],added+old,atol=2e-6,rtol=2e-5)
   self.assertGreater(float(old.norm()),0);geo=e.geometry(state,d);self.assertLess(geo['second_exit_decomposition']['identity']['max_abs'],2e-6)
   for n in('X1','X2','X3','H1','H2','H3'):self.assertLess(geo['sources'][n]['reconstruction']['max_abs'],3e-6)
 def test_region_drops_keep_other_positions_and_do_not_equal_early(self):
  for model in('r2_permute','r3_permute'):
   _,e=tiny(model);p,m,row,d=inputs();captured={};head=e.coda;states=[]
   def observe(h):states.append(h.clone());return head(h)
   with patch.object(e,'coda',side_effect=observe):out,audit=e.collect(p,m,row,d,list(range(4)))
   byname=dict(zip(out,states));hf=byname['E'+str(e.loops)];he=byname['E'+str(e.loops-1)];e.prepare(p,m)
   for region in config.DROP_REGIONS:
    selected=e.masks(d)[region];actual=byname['drop_last_'+region]
    self.assertTrue(torch.equal(actual[:,selected],he[:,selected]));self.assertTrue(torch.equal(actual[:,~selected],hf[:,~selected]))
   self.assertFalse(torch.equal(byname['drop_last_options'],he))
 def test_all_loop_knockouts_against_independent_list_slot_equations(self):
  for model in('r2_permute','r3_permute'):
   _,e=tiny(model);p,m,row,d=inputs();out,audit=e.collect(p,m,row,d,list(range(4)))
   with torch.inference_mode():
    for name,meta in config.names(model,True).items():
     if meta['kind']!='attention':continue
     hs,_,_,_=independent(e,p,m,meta['edge'],meta['loops']);expected=e.coda(hs[meta['exit']-1])[d['candidate_ids']]
     torch.testing.assert_close(torch.tensor(out[name]['candidate_logits']),expected,atol=3e-6,rtol=2e-5)
   self.assertEqual(set(out),set(config.names(model,True)))
 def test_U2_direct_entry_joint_use_damaged_reader_and_retain_memory(self):
  _,e=tiny();p,m,row,d=inputs();e.prepare(p,m)
  with e.observed(),torch.inference_mode():
   state=e.exits(e.normal(p));snapshot=state['memories'][2].clone();paths,audit=e.path_states(state)
   u2=state['values'][3];w2=state['writes'][2];entry=state['queries'][2]-(w2*state['reads']['X3']).sum(-1)[:,:,None]*u2
   hs,queries,values,writers=independent(e,p,m,changed_entry=entry);damagedr=e.core.routers['read_final'](entry).softmax(-1)
   torch.testing.assert_close(paths['remove_U2_entry'],hs[2],atol=2e-6,rtol=2e-5)
   torch.testing.assert_close(paths['remove_U2_both'],hs[2]-(w2*damagedr).sum(-1)[:,:,None]*u2,atol=2e-6,rtol=2e-5)
   self.assertTrue(torch.equal(snapshot,state['memories'][2]));self.assertGreater(audit['changed_final_reader_distance']['mean'],0)
 def test_causal_mask_probabilities_future_and_SEP_invariance(self):
  _,e=tiny(backend='eager');p,m,row,d=inputs();e.prepare(p,m);mask,info=e.knockout(d,'OA')
  self.assertTrue(torch.isneginf(mask[0,0,5:7,1:3]).all());self.assertTrue(torch.isfinite(mask[0,0].diagonal()).all())
  with e.observed(),torch.inference_mode():
   a=e.exits(e.normal(p));changed=p.clone();changed[:,5:]+=10;b=e.exits(e.normal(changed))
   for i in a['hs']:torch.testing.assert_close(a['hs'][i][:,:4],b['hs'][i][:,:4],atol=0,rtol=0)
 def test_null_regions_ratios_finite_guard_and_identity_rejection(self):
  _,e=tiny();p,m,row,d=inputs();out,audit=e.collect(p,m,row,d,list(range(4)),audio='donor')
  self.assertEqual(audit['geometry']['sources']['X1']['candidate_0_body']['tokens'],0)
  self.assertEqual(audit['geometry']['sources']['X1']['candidate_0_body']['sources']['prelude']['alpha_mean_variance'],[None,None])
  bad=p.clone();bad[0,0,0]=float('nan')
  with self.assertRaises(ValueError):e.collect(bad,m,row,d,list(range(4)))
  obj,_=tiny('r2_permute')
  with self.assertRaises(ValueError):engine.Engine(obj,'r3_permute')
class Inputs(unittest.TestCase):
 def test_actual_preflight_all_models_and_sealed_binding_rejection(self):
  from samsone_stage1 import environment
  base=Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis\region_strength_returned/l1428_correct/formal_20261220_183725605510456/step-4264')
  rows=json.loads((base/'input_catalog.json').read_text(encoding='utf-8'))[:3];plan=json.loads((base/'audio_plan.json').read_text(encoding='utf-8'))
  with tempfile.TemporaryDirectory()as temp:
   root=Path(temp);rd=root/'out/reference';rd.mkdir(parents=True);(rd/'input_catalog.json').write_text(json.dumps(rows),encoding='utf-8')
   for model,spec in config.MODELS.items():
    obj,_=tiny(model,public=True);ds=[data.describe(obj,r)for r in rows];(rd/'prompts.json').write_text(json.dumps([data.base_description(d)for d in ds]),encoding='utf-8')
    a=config.resolve(config.parser().parse_args(['--task',model+'_correct','--output-root',str(root/'out'),'--reference-root',str(root/'old')]))
    runtime=importlib.import_module(spec['runtime']);modelaudit=dict(checkpoint_sha256='fixture_'+model,tokenizer={},text_config={},whisper_config={},feature_extractor_config={},s2_restore=dict(training_dataset_seal_recorded='same_fixture_seal'))
    with patch.object(environment,'check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(reference,'identity',return_value={'fixture':True}),patch.object(data,'catalog',return_value=(rows,{})),patch.object(data,'prepare_plan',return_value=plan),patch.object(runtime,'construct',return_value=(obj,modelaudit)):
     result=preflight.admission(a);self.assertEqual(result[-1]['training_dataset_seal'],'same_fixture_seal');self.assertEqual(result[2],ds);self.assertEqual(set(result[-1]['bindings']),set(config.BINDINGS))
     a.expected_checkpoint_sha256='wrong'
     with self.assertRaisesRegex(ValueError,'checkpoint'):preflight.admission(a)
 def test_long_context_not_truncated_and_empty_duplicate_candidate_ownership(self):
  obj,_=tiny('r2_permute',public=True)
  row=dict(question='What happened? '+'sound '*700,choices=['same','same','','different'],gold_slot=None,answer='unmapped')
  row=next(data.rotations(row))[2];d=data.describe(obj,row);self.assertGreater(len(d['token_ids']),500);self.assertEqual(d['candidate_body_ends'][2],-1)
  self.assertNotEqual(d['candidate_body_ends'][0],d['candidate_body_ends'][1]);obj.model.text_model.model.config.max_position_embeddings=len(d['regions'])
  with self.assertRaises(ValueError):data.describe(obj,row)
 def test_full_MMARR_cyclic_BPE_goldblind_and_decision_counts(self):
  obj,_=tiny('r2_permute',public=True);a=types.SimpleNamespace(metadata_json=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'),audio_root=Path('absent'));rows,_=data.catalog(a);count=0
  for row in rows:
   for shift,order,v in data.rotations(row):
    d=data.describe(obj,v);self.assertEqual(d,data.describe(obj,dict(v,gold_slot=None,answer='DO NOT READ',transcription='DO NOT READ')))
    self.assertEqual(len(d['option_body_ids']),len(d['fine_regions']));self.assertEqual(d['fine_regions'][51],'sep2');count+=1
    for j,end in enumerate(d['candidate_body_ends']):
     if end>=0:self.assertEqual(d['option_body_ids'][end],j)
  self.assertEqual(count,3653);self.assertEqual(sum(len(config.inventory(t,r))for t in config.TASKS for r in rows),109672)
 def test_real_A457_results_CPU_import_and_source_provenance(self):
  with tempfile.TemporaryDirectory()as temp:
   a=types.SimpleNamespace(output_root=Path(temp),reference_root=Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis\region_strength_returned'))
   doc=reference.prepare(a);self.assertEqual(doc['decisions'],21918);self.assertFalse(doc['model_inference_run']);self.assertEqual(reference.validate(a.output_root),doc)
   before={p.name:config.file_sha(p)for p in(a.output_root/'reference').iterdir()if p.is_file()};reference.prepare(a);self.assertEqual(before,{p.name:config.file_sha(p)for p in(a.output_root/'reference').iterdir()if p.is_file()})
   target=a.output_root/'reference/a_correct.jsonl';target.write_bytes(target.read_bytes()+b'bad')
   with self.assertRaises(ValueError):reference.identity(a.output_root)
 def test_readonly_native_audio_cache_and_projector_isolation(self):
  from test_samsone356m_mesh_region_strength import Inputs as Parent
  Parent('test_prior_frontend_cache_readonly_and_projector_isolation_real_WAV').test_prior_frontend_cache_readonly_and_projector_isolation_real_WAV()
class Entries(unittest.TestCase):
 def test_nine_jobs_three_CPU_models_released_failure_isolation_and_preview(self):
  events=[]
  def admit(job,path):
   events.append('released_'+job.variant)
   return dict(status='READY_FOR_GPU',prepared_audio_plan=[],training_dataset_seal='same',bindings={k:'same'if k in('catalog','prompts','rotations','audio_plan','reference')else job.variant+k for k in config.BINDINGS})
  def vc(*args,**kw):events.append('vc');return types.SimpleNamespace(returncode=0,stdout='fixture',stderr='')
  with tempfile.TemporaryDirectory()as temp,patch.object(config,'root',return_value=Path(temp)),patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch.object(reference,'prepare',return_value={'decisions':21918}),patch.object(submit,'admit',side_effect=admit),patch.object(subprocess,'run',side_effect=vc),contextlib.redirect_stdout(io.StringIO()):
   self.assertEqual(submit.main(['all']),0);self.assertEqual(events,[*('released_'+m for m in config.MODELS),*['vc']*9]);events.clear()
   self.assertEqual(submit.main(['all','--preflight-only']),0);self.assertEqual(events,[*('released_'+m for m in config.MODELS)]);events.clear()
   with patch.object(submit,'admit',side_effect=lambda j,p:dict(status='FAILED')if j.variant=='r2_permute'else admit(j,p)):
    self.assertEqual(submit.main(['all']),1);self.assertEqual(events,['released_r3_permute','released_r3_original',*['vc']*6])
  for target in('all',*config.MODELS,*config.TASKS):
   with patch.object(reference,'prepare',side_effect=AssertionError('preview reads prior')),patch.object(subprocess,'run',side_effect=AssertionError('preview submits')),contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main([target,'--check-args']),0)
 def test_actual_worker_interrupt_resume_completed_and_pack_all_nine_tasks(self):
  import soundfile as sf,numpy as np
  from samsone356m_mesh_second_loop.frontend import inspect_audio
  with tempfile.TemporaryDirectory()as temp,patch.object(config,'ROWS',3):
   root=Path(temp);ar=root/'audio';ar.mkdir();rows=[];plan=[]
   for i in range(3):
    path=ar/(str(i)+'.wav');sf.write(path,np.sin(np.arange(4000+i*23)/31),16000,subtype='PCM_16')
    r=dict(row_index=i,id=str(i),question='Which sound?',choices=['one','two','three'][:2+i%2],gold_slot=1,answer='two',audio_relative=path.name,official_record={});r['prompt']=next(data.rotations(r))[2]['prompt'];rows.append(r)
    plan.append(dict(inspect_audio(path),audio_relative=path.name,source_fold=0,source_group=str(i),row_index=i,donor_row=(i+1)%3,duration_relative_error=0))
   metadata=root/'meta.json';metadata.write_text(json.dumps(rows),encoding='utf-8');refdoc={'fixture':True}
   seal=patch.object(config,'CANONICAL_PLAN_SHA',config.sha(plan));seal.start();self.addCleanup(seal.stop)
   def admit(a,device='cpu'):
    torch.manual_seed(771);obj,_=tiny(a.variant,public=True);ds=[data.describe(obj,r)for r in rows]
    b=dict(checkpoint='fixture_'+a.variant,catalog=config.sha(rows),prompts=config.sha(ds),rotations='same',audio_plan=config.sha(plan),source=config.source_identity(),assets='fixture',reference=config.sha(refdoc))
    return obj,rows,ds,plan,dict(bindings=b,dataset_audit=dict(metadata_sha256=config.file_sha(metadata)),fixture=True)
   for task in config.TASKS:
    a=config.resolve(config.parser().parse_args(['--task',task,'--metadata-json',str(metadata),'--audio-root',str(ar),'--dataset-dir',str(ar),'--output-root',str(root/'out'),'--prior24-root',str(root/'prior'),'--reference-root',str(root/'refsource')]))
    actual=engine.Engine.collect
    def interrupted(e,*args,**kw):
     if args[2]['row_index']==1:raise RuntimeError('intentional interruption')
     return actual(e,*args,**kw)
    with patch.object(preflight,'admission',side_effect=admit),patch.object(engine.Engine,'collect',new=interrupted),contextlib.redirect_stdout(io.StringIO()):
     with self.assertRaisesRegex(RuntimeError,'intentional'):worker.run(a,dict(name='CPU fixture'),'cpu')
    self.assertEqual(len(storage.Journal(a.output_dir,rows,task).rows),1)
    with(a.output_dir/'questions.jsonl').open('ab')as f:f.write(b'{partial')
    with patch.object(preflight,'admission',side_effect=admit),contextlib.redirect_stdout(io.StringIO()):worker.run(a,dict(name='CPU fixture'),'cpu')
    self.assertTrue(list(a.output_dir.glob('*.partial-*.bin')));cfg,_,_,_,qs,report=storage.complete(a.output_dir,task);self.assertEqual(report['rows_completed'],3)
    before=(a.output_dir/'questions.jsonl').read_bytes()
    with patch.object(preflight,'admission',side_effect=admit),patch.object(engine.Engine,'collect',side_effect=AssertionError('completed inferred')),contextlib.redirect_stdout(io.StringIO()):worker.run(a,dict(name='CPU fixture'),'cpu')
    self.assertEqual(before,(a.output_dir/'questions.jsonl').read_bytes());broken=copy.deepcopy(qs[0]);next(iter(broken['decisions'].values()))['candidate_probabilities'][0]=999;broken['record_sha256']=config.sha({k:v for k,v in broken.items()if k!='record_sha256'})
    with self.assertRaises(ValueError):storage.validate(broken,rows[0],task)
   rf=root/'out/reference';rf.mkdir()
   for name in reference.FILES:(rf/name).write_text('{}\n',encoding='utf-8')
   for audio in config.AUDIOS:
    source=root/'out'/('r2_permute_'+audio)/config.MODELS['r2_permute']['run']/'step-4264/questions.jsonl'
    qs=[json.loads(line)for line in source.read_text(encoding='utf-8').splitlines()]
    (rf/('a_'+audio+'.jsonl')).write_text(''.join(json.dumps(dict(row_index=q['row_index'],input_provenance=q['input_provenance']))+'\n'for q in qs),encoding='utf-8')
   with patch.object(reference,'validate',return_value=refdoc),patch.object(reference,'identity',return_value=dict(decisions=42)),contextlib.redirect_stdout(io.StringIO()):self.assertEqual(pack.main(['all','--output-root',str(root/'out')]),0)
   import tarfile
   with tarfile.open(root/'out'/(config.NAME+'_all_results.tar.gz'))as tar:
    ns=tar.getnames();self.assertEqual(len(ns),80);self.assertIn('reference/a_correct.jsonl',ns);self.assertFalse(any('cache'in n or'traces'in n for n in ns))
