"""Offline real tiny32/learned branches; never production weights or GPU claims."""
import ast,copy,importlib,io,json,math,os,re,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
common.offline();common.vendor();torch.set_num_threads(1)
from samsone.models.projectors import NonLinearProjector
from transformers import LlamaConfig,LlamaForCausalLM
from samsone356m_repool_v2_internal_analysis import config,branch,geometry,storage,util,data,statistics,engine,worker,preflight,submit,pack

def fixture(variant='v2a',backend='sdpa'):
 torch.manual_seed(7623)
 lm=LlamaForCausalLM(LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=32,num_attention_heads=2,num_key_value_heads=1,vocab_size=32,tie_word_embeddings=True,use_cache=False,max_position_embeddings=8192)).float().eval();lm.set_attn_implementation(backend);lm.generation_config.use_cache=False
 text=torch.nn.Module();text.model=lm;text.embedding_layer=lm.get_input_embeddings();audio=torch.nn.Module();audio.text_model=text;audio.projector=NonLinearProjector(384,16,dropout_p=0.);audio.sep_token=torch.nn.Parameter(torch.randn(16))
 spec=config.registration(variant);core=importlib.import_module(spec['package']+'.recurrent').install(lm,audio.projector)
 with torch.no_grad():
  for router in core.routers.values():router.weight.normal_(0,.15);router.bias.zero_()
  m=core.repool;m.gamma_logit.fill_(.7);m.fusion_scale.copy_(torch.tensor([1.,-.7,.5,.9]));m.window_gate_scale.copy_(torch.tensor([1.,.3,-.5,.8]));m.window_gate_bias.copy_(torch.tensor([.2,-.4,.7,.3]));m.projector2.linear1.weight.add_(torch.randn_like(m.projector2.linear1.weight)*.01)
  if variant=='v2b':m.v.weight.add_(torch.randn_like(m.v.weight)*.03);m.o.weight.add_(torch.randn_like(m.o.weight)*.03)
  if variant=='v2c':m.relevance_vector.normal_(0,.3);m.relevance_gamma_logit.fill_(.4)
 fine=['sep1']+['audio']*50+['sep2']+['question']*4;body=[-1]*len(fine);label=body.copy();query=[-1]*4
 for i in range(4):fine+=['options']*4;body +=[-1,-1,i,i];label+=[i,i,-1,-1];query +=[-2,-2,i,i]
 fine+=['answer']*3;body+=[-1]*3;label+=[-1]*3;query +=[-2]*3
 d=dict(fine_regions=fine,regions=fine,option_body_ids=body,option_label_ids=label,candidate_ids=[3,4,5,6]);q=dict(option_ids=query)
 raw=torch.randn(1,1500,384);valid=torch.arange(1500)[None]<1007;average=raw.reshape(1,50,30,384).mean(2)
 context=dict(raw=raw,valid=valid,average=average);prefix=torch.randn(1,len(fine),16);mask=torch.ones(1,len(fine),dtype=torch.long)
 row=dict(row_index=0,id='fixture',question='fixture question',choices=['aa','bb','cc','dd'],answer='cc',gold_slot=2,gold_status='unique',prompt='fixture question a) aa b) bb c) cc d) dd',task='sound',difficulty='medium')
 instance=types.SimpleNamespace(model=audio);audio.eval().requires_grad_(False)
 return instance,prefix,mask,row,d,q,context

def get(variant):
 obj,p,m,row,d,q,ctx=fixture(variant);e=engine.Engine(obj,variant);e.prepare(p,m)
 with torch.inference_mode():
  state=e.first(p);qr=torch.tensor([-2]*52+q['option_ids']);queries=branch.extract_queries(e.module,state['u1'][0],qr);rs=branch.retrieve(e.module,queries,ctx,variant)
 return obj,e,state,rs,p,m,row,d,q,ctx

class BranchTests(unittest.TestCase):
 def test_learned_parameter_scale_audit_is_readonly(self):
  for v in config.FAMILIES:
   obj,e,*_=get(v);before={k:x.clone()for k,x in obj.model.state_dict().items()};audit=branch.parameter_audit(e.module,obj.model.projector)
   self.assertGreater(audit['gamma'],0);self.assertGreater(audit['P2_vs_P1']['linear1.weight']['difference_norm'],0);self.assertFalse(audit['historical_training_gradients_available'])
   self.assertTrue(all(torch.equal(before[k],x)for k,x in obj.model.state_dict().items()))
 def test_exact_production_and_independent_dense_all_variants(self):
  for v in config.FAMILIES:
   obj,e,s,rs,p,mask,row,d,q,ctx=get(v)
   from samsone356m_repool_v2_internal_analysis.frontend import native_context
   nc=native_context(ctx,q,p.shape[1],'cpu')
   with torch.inference_mode():
    delta,_=branch.compose(e.module,rs,v);native=e.module(s['u1'],s['x2'],nc['audio_raw'],nc['audio_valid_frames'],nc['audio_average'],nc['audio_assignment'],nc['audio_positions'],nc['query_regions'])[0]
    family=config.FAMILIES[v][0];reference=importlib.import_module(family+'.repool').reference_delta(e.module,s['u1'],s['x2'],nc,'v2a_init214'if v=='v2a'else v)
   torch.testing.assert_close(branch.scatter(p,delta),native,rtol=2e-5,atol=3e-6);torch.testing.assert_close(native,reference,rtol=2e-5,atol=3e-6)
   self.assertTrue(torch.equal(delta[:,34:],torch.zeros_like(delta[:,34:])))
 def test_coarse_preserves_means_gate_beta_and_mask(self):
  for v in config.FAMILIES:
   _,e,s,rs,_,_,_,_,q,ctx=get(v);coarse=branch.coarse(ctx['raw'],ctx['valid']);mask=ctx['valid'].reshape(1,50,30)
   def mean(x):return(x.reshape(1,50,30,384)*mask[...,None]).sum(2)/mask.sum(2).clamp_min(1)[...,None]
   torch.testing.assert_close(mean(coarse),mean(ctx['raw']),rtol=1e-5,atol=2e-7);self.assertTrue(torch.equal(coarse[~ctx['valid']],ctx['raw'][~ctx['valid']]))
   queries=branch.extract_queries(e.module,s['u1'][0],torch.tensor([-2]*52+q['option_ids']));changed=branch.retrieve(e.module,queries,dict(ctx,raw=coarse),v)
   torch.testing.assert_close(changed['gate'],rs['gate'],atol=2e-7,rtol=2e-6)
   torch.testing.assert_close(changed['fusion'][0]['beta'],rs['fusion'][0]['beta'],atol=2e-7,rtol=2e-6)
 def test_shuffle_strata_reproducibility_and_energy(self):
  _,e,s,rs,p,mask,row,d,q,ctx=get('v2c');g=rs['gate'];changed,mapping=branch.shuffle_gate(g,rs['counts'],'fixed',1701);again,m2=branch.shuffle_gate(g,rs['counts'],'fixed',1701)
  self.assertTrue(torch.equal(changed,again));self.assertEqual(mapping,m2);self.assertTrue(torch.equal(g.sort().values,changed.sort().values));self.assertTrue(torch.equal(rs['counts'][0],rs['counts'][0,torch.tensor(mapping[0])]))
  self.assertGreater(float((changed-g).abs().sum()),0)
  with torch.inference_mode():
   normal=branch.compose(e.module,rs,'v2c')[0];delta,audit=branch.intervention(e.module,rs,'v2c','Shuffle-Gate-1701-NormMatched','fixed',normal)
  torch.testing.assert_close(delta.norm(),normal.norm(),atol=2e-6,rtol=2e-6);self.assertTrue(audit['normmatch']['defined'][0])
  zero,a=branch.norm_match(torch.zeros_like(normal),normal);self.assertFalse(a['defined'][0]);self.assertTrue(torch.equal(zero,torch.zeros_like(zero)))
 def test_c_detail_relevance_gate_and_uniform_semantics(self):
  _,e,s,rs,*_=get('v2c')
  with torch.inference_mode():
   full,parts=branch.compose(e.module,rs,'v2c');detail=branch.intervention(e.module,rs,'v2c','Detail-Only','x')[0];rel=branch.intervention(e.module,rs,'v2c','Relevance-Only','x')[0]
   torch.testing.assert_close(full,detail+rel,atol=1e-7,rtol=1e-6)
   for name in ('Mean-Gate','Unit-Gate'):
    delta,_=branch.intervention(e.module,rs,'v2c',name,'x');gate=rs['active'].float()if name=='Unit-Gate'else (rs['gate']*rs['active']).sum(-1,keepdim=True)/rs['active'].sum(-1,keepdim=True)*rs['active'];_,pp=branch.compose(e.module,rs,'v2c',gate=gate)
    torch.testing.assert_close(pp['relevance'],torch.zeros_like(pp['relevance']),atol=1e-7,rtol=0)
   uniform=rs['context']['valid'].reshape(1,50,30).float()/rs['counts'].clamp_min(1)[...,None];_,pp=branch.compose(e.module,rs,'v2c',weights=uniform[:,None].expand_as(rs['weights']))
   torch.testing.assert_close(pp['detail'],torch.zeros_like(pp['detail']),atol=5e-6,rtol=0);torch.testing.assert_close(pp['relevance'],parts['relevance'])
 def test_head_permutation_control_and_mismatch_are_different(self):
  _,e,s,rs,p,*_=get('v2b');m=e.module
  with torch.inference_mode():
   normal,pp=branch.compose(m,rs,'v2b');wrong=branch.intervention(m,rs,'v2b','Head-Swap-1','x')[0];self.assertGreater(float((wrong-normal).norm()),1e-5)
   # Consistent p/V/O block relabelling is functionally identical.
   values=m.v(rs['context']['raw']).reshape(1,50,30,4,96).permute(0,3,1,2,4);valid=rs['context']['valid'].reshape(1,50,30);uniform=valid.float()/rs['counts'].clamp_min(1)[...,None]
   permutation=torch.tensor([2,0,3,1]);heads=(values[:,permutation]*((rs['weights'][:,permutation]-uniform[:,None])*rs['active'][:,None,:,None])[...,None]).sum(3);joined=heads.permute(0,2,1,3).reshape(1,50,384)
   blocks=m.o.weight.reshape(384,4,96)[:,permutation].reshape(384,384);projected=torch.nn.functional.linear(joined,blocks)
   torch.testing.assert_close(projected,pp['projected_heads'].sum(1),atol=1e-6,rtol=1e-5)
 def test_empty_query_single_window_and_fixed_fusion_gate(self):
  _,e,s,rs,p,mask,row,d,q,ctx=get('v2c')
  empty=branch.retrieve(e.module,{},ctx,'v2c');delta,_=branch.compose(e.module,empty,'v2c');torch.testing.assert_close(delta,torch.zeros_like(delta),atol=1e-7,rtol=0)
  with torch.inference_mode():
   prior,_=branch.intervention(e.module,rs,'v2c','Fixed-Fusion','x');frozen,_=branch.intervention(e.module,rs,'v2c','Fixed-Fusion-Frozen-Gate','x')
  self.assertGreater(float((prior-frozen).norm()),1e-6)
  valid=ctx['valid'].clone();valid[:,30:]=False;one=branch.retrieve(e.module,branch.extract_queries(e.module,s['u1'][0],torch.tensor([-2]*52+q['option_ids'])),dict(ctx,valid=valid),'v2c');_,pp=branch.compose(e.module,one,'v2c');torch.testing.assert_close(pp['relevance'],torch.zeros_like(pp['relevance']))

class EngineTests(unittest.TestCase):
 def test_real32_all_conditions_geometry_and_restore_all_models(self):
  for variant in config.FAMILIES:
   obj,p,mask,row,d,q,ctx=fixture(variant);e=engine.Engine(obj,variant);before={k:v.clone()for k,v in obj.model.state_dict().items()};donor=dict(ctx,raw=ctx['raw'].flip(1));donor['average']=donor['raw'].reshape(1,50,30,384).mean(2)
   qp=(p.clone()*.93,mask,d,q)
   result,audit,arrays,cache=e.collect(p,mask,row,d,q,ctx,donor,qp,[0,1,2,3],0,True)
   self.assertEqual(set(result),set(config.main_conditions(variant,0,True)));self.assertEqual(set(audit['layers']),{'Core2-L14-input','L18','L22','L25','L28','FinalRead','L32-preNorm','FinalNorm'})
   self.assertTrue(audit['validation']['native_full']['candidate_argmax_equal']);self.assertLess(audit['validation']['native_full']['max_abs'],2e-4)
   self.assertIsNone(audit['layers']['Core2-L14-input']['candidate_difference']['ratio'])
   restored,ra=e.restore(p,mask,row,d,cache,ctx,q,True);self.assertEqual(set(restored),set(config.restore_conditions(variant)))
   for l in config.LAYERS:torch.testing.assert_close(torch.tensor(restored[f'Restore-L{l}-all']['candidate_logits']),torch.tensor(result['Full']['candidate_logits']),atol=3e-5,rtol=2e-5)
   torch.testing.assert_close(torch.tensor(restored['Self-L18']['candidate_logits']),torch.tensor(result['RePool-Off']['candidate_logits']),atol=3e-5,rtol=2e-5)
   self.assertTrue(all(torch.equal(before[k],v)for k,v in obj.model.state_dict().items()));self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
 def test_shift_only_rq1_and_undefined_candidate_energy(self):
  obj,p,mask,row,d,q,ctx=fixture('v2a');row['gold_slot']=1;e=engine.Engine(obj,'v2a');result,a,arrays,cache=e.collect(p,mask,row,d,q,ctx,ctx,None,[1,2,3,0],1)
  self.assertEqual(set(result),set(config.BASE[:-1]));self.assertEqual(arrays,{});self.assertIsNone(cache)
  zero=geometry.layer(p,p,d);self.assertFalse(zero['candidate_difference']['defined']);self.assertIsNone(zero['candidate_difference']['ratio'])

class ContractsTests(unittest.TestCase):
 def test_targets_exact_source_and_no_overlapping_output(self):
  self.assertEqual(len(config.TASKS),12)
  for v in config.FAMILIES:
   a=config.resolve(config.parser().parse_args(['--task',v+'_mmar_main']));self.assertEqual(a.checkpoint.name,'model--step-8528.ckpt');self.assertIn(config.registration(v)['run'],str(a.checkpoint));self.assertEqual(a.initial_checkpoint.name,'model--step-214.ckpt'if v=='v2a'else'samsone_356m_model_bf16.ckpt')
  a=config.parser().parse_args(['--task','v2a_mmar_main','--output-root',str(common.ROOT)])
  with self.assertRaises(ValueError):config.resolve(a)
  self.assertEqual(len(config.source_identity()),64)
 def test_source_first_subset_is_gold_blind_and_stable(self):
  rows=[dict(id=str(i),task=['sound','speech','music'][i%3],difficulty=['easy','hard'][i%2],choices=['x']*(2+i%3),answer='x')for i in range(1000)];plan=[dict(valid_samples=16000*(1+i%25),source_group=str(i//2))for i in range(1000)]
  a=data.select_subset(rows,plan,300);other=[dict(r,answer='different')for r in rows];self.assertEqual(a,data.select_subset(other,plan,300));self.assertEqual(len(a),300);self.assertEqual(len({plan[i]['source_group']for i in a}),300)
 def test_state_cache_checksum_binding_and_clean_transfer_boundary(self):
  _,e,state,rs,p,mask,row,d,q,ctx=get('v2a')
  with e.observed(),torch.inference_mode():full=e.second_branch(state,p*.001,capture=True);off=e.second_branch(state,torch.zeros_like(p),capture=True)
  arrays=e.freeze(state,full,off)
  with tempfile.TemporaryDirectory()as temp:
   receipt=storage.save_state(temp,0,arrays,'binding','prefix',d);restored=storage.load_state(temp,0,receipt,'binding','prefix',d,'cpu');self.assertEqual(set(restored),set(arrays))
   with self.assertRaises(ValueError):storage.load_state(temp,0,receipt,'wrong','prefix',d,'cpu')
   path=Path(temp)/'_state_cache/row_0000.npz';path.write_bytes(path.read_bytes()+b'changed')
   with self.assertRaises(ValueError):storage.load_state(temp,0,receipt,'binding','prefix',d,'cpu')

class StatisticsTests(unittest.TestCase):
 def test_temperature_bootstrap_no_effect_and_content_alignment(self):
  z=np.array([[6.,0.],[6.,0.],[0.,6.],[0.,6.]]);y=np.array([0,1,1,0]);T=statistics.fit_temperature(z,y,np.ones(4));self.assertGreater(T,1)
  boot=statistics.Bootstrap([0,0,1,2],reps=200);zero=boot.effect(np.zeros(4));self.assertEqual(zero['mean'],0);self.assertEqual(zero['ci_low'],0);self.assertEqual(zero['ci_high'],0)
  intervals=boot.simultaneous(np.array([[1.,2.],[1.,2.],[1.,2.],[1.,2.]]));self.assertEqual(intervals,[(1.,1.),(2.,2.)])
 def test_paired_flip_counts_are_per_view_then_per_question(self):
  cat=[dict(choices=['a','b'])for _ in range(1000)];records=[dict(row_index=0,decisions={
   'r00/Full':dict(correct=True,predicted_original_slot=0),'r00/RePool-Off':dict(correct=False,predicted_original_slot=1),
   'r01/Full':dict(correct=False,predicted_original_slot=1),'r01/RePool-Off':dict(correct=True,predicted_original_slot=0)})]
  flips=statistics.flip_scores(records,cat,'Full','RePool-Off','balanced');self.assertEqual(flips['corrections'][0],.5);self.assertEqual(flips['degradations'][0],.5);self.assertEqual(flips['prediction_flips'][0],1)
  records[0]['decisions']['r01/Full']['correct']=False;records[0]['decisions']['r01/RePool-Off']['correct']=False;self.assertEqual(statistics.flip_scores(records,cat,'Full','RePool-Off','balanced')['wrong_to_different_wrong'][0],.5)

 def test_real_complete1000_summary_pack_and_corruption_diagnosis(self):
  from samsone356m_internal_common.engine import record
  from samsone356m_repool_v2_internal_analysis import summarize
  from samsone_eval.storage import append_line
  import tarfile
  row=dict(row_index=0,id='fixture',question='fixture',choices=['first','second'],prompt='fixture a) first b) second',answer='first',gold_slot=0,gold_status='unique',task='sound',difficulty='medium')
  catalog=[dict(row,row_index=i,id='fixture_'+str(i))for i in range(1000)];plan=dict(rows=[dict(row_index=i,restore_selected=i<300,query_donor_row=i^1,donor_row=i^1,source_fold=(i//2)%5,dependency_component=str(i//2))for i in range(1000)])
  views=[[dict(description='explicit schema fixture')]for i in range(1000)];task='v2a_mmar_main'
  templates={}
  for shift in range(2):
   order=[0,1]if shift==0 else[1,0];view=dict(row,gold_slot=order.index(0),choices=[row['choices'][j]for j in order])
   for name in config.main_conditions('v2a',shift,True):
    z=torch.linspace(-1.,1.,32);z[3]=2.+(.2 if name=='Full'else 0);z[4]=1.;templates[f'r{shift:02d}/'+name]=record(z,view,dict(candidate_ids=[3,4]),order,name,list(range(13,32)),32 if name=='Early'else 47)
  with tempfile.TemporaryDirectory()as temp:
   root=Path(temp);directory=pack.directory(root,task);directory.mkdir(parents=True);bindings=dict(catalog=common.sha(catalog),views=common.sha(views),plan=common.sha(plan),checkpoint='explicit_fixture',assets='explicit_fixture',source='explicit_fixture')
   cfg=dict(schema=1,task=task,spec=config.registration('v2a'),protocol=config.protocol(),bindings=bindings,binding_hash=common.sha(bindings),synthetic_schema_fixture=True)
   for name,value in [('run_config.json',cfg),('input_catalog.json',catalog),('views.json',views),('plan.json',plan),('model_audit.json',dict(bindings=bindings,binding_hash=common.sha(bindings)))]:util.write(directory/name,value)
   arrays=dict(router_probabilities=np.full((6,75,5),.2,dtype=np.float32),window_gate=np.ones((1,50),dtype=np.float32),weights=np.full((1,4,50,30),1/30,dtype=np.float32),injection_norm=np.ones((1,50),dtype=np.float32),valid_counts=np.full((1,50),30,dtype=np.int64))
   prototype=util.save_arrays(directory/'prototype.npz',arrays);payload=(directory/'prototype.npz').read_bytes()
   first=dict(layer_trace=list(range(28)),router_trace=list(config.ROUTERS),final_norm_calls=0)
   for i,r in enumerate(catalog):
    relative=f'compact/row_{i:04d}.npz';path=directory/relative;path.parent.mkdir(exist_ok=True);path.write_bytes(payload);artifact=dict(prototype,file=path.name,relative=relative)
    va={f'r{s:02d}':dict(order=[0,1]if s==0 else[1,0],prefix_sha256='explicit fixture',description_sha256='explicit fixture',audit=dict(first_trace=first,validation=dict(native_full=dict(max_abs=0.,candidate_argmax_equal=True))))for s in range(2)}
    item=dict(row_index=i,id=r['id'],sample_sha256=common.sha(r),decisions=templates,views=va,artifacts=[artifact]);item['record_sha256']=common.sha(item);append_line(directory/'questions.jsonl',item);append_line(directory/'progress.jsonl',storage.Journal.event(item))
   util.write(directory/'analysis_report.json',dict(status='PASS',task=task,smoke_only=False,rows_completed=1000,identity_sha256=common.sha(cfg),model_state_unchanged=True,source_unchanged=True,native_checks=4,numerical_review_required=False,questions_sha256=common.file_sha(directory/'questions.jsonl'),decisions_completed=1000*len(templates)))
   (directory/'_state_cache').mkdir();(directory/'_state_cache/private_hidden.npz').write_bytes(b'NEVER INCLUDE');storage.complete(directory,task)
   with patch('sys.stdout',new=io.StringIO()):self.assertEqual(summarize.main([task,'--output-root',str(root),'--bootstrap-reps','100']),0)
   statistics_doc=util.read(root/'analysis_summary'/task/'statistics.json');self.assertGreater(len(statistics_doc['effects']),0);self.assertEqual(statistics_doc['summary'][0]['n_accuracy'],1000)
   with patch('sys.stdout',new=io.StringIO()):self.assertEqual(pack.main([task,'--output-root',str(root)]),0)
   with tarfile.open(root/(config.NAME+'_'+task+'_results.tar.gz'))as tar:names=tar.getnames();self.assertFalse(any('_state_cache'in x for x in names));self.assertTrue(any('statistics.json'in x for x in names))
   damaged=util.read(directory/'analysis_report.json');damaged['status']='FAILED';util.write(directory/'analysis_report.json',damaged)
   with patch('sys.stdout',new=io.StringIO())as output:self.assertEqual(pack.main([task,'--output-root',str(root),'--diagnose']),1)
   self.assertEqual(json.loads(output.getvalue())['tasks'][task]['status'],'FAILED')

class WorkflowTests(unittest.TestCase):
 def test_real_native_bpe_query_regions_all_cyclic_views(self):
  from transformers import AutoTokenizer
  # Execute the unchanged native text method bodies without importing the
  # unrelated unavailable local TorchAudio feature-extractor dependency.
  source=common.PACKAGE/'vendor/samsone/inference/models.py';tree=ast.parse(source.read_text(encoding='utf-8'));owner=next(x for x in tree.body if isinstance(x,ast.ClassDef)and x.name=='SamsoneModel');methods=[x for x in owner.body if isinstance(x,ast.FunctionDef)and x.name in ('_tokenize','_normalise_prompt')];cls=ast.ClassDef(name='NativeTextMethods',bases=[],keywords=[],body=methods,decorator_list=[]);unit=ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[]));scope=dict(torch=torch,re=re,ATTENTION_MASK_KEY='attention_mask');exec(compile(unit,str(source),'exec'),scope);Native=scope['NativeTextMethods']
  tokenizer=AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m',local_files_only=True);tokenizer.pad_token=tokenizer.eos_token
  tokens={int(v):int(k)for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
  obj,*_=fixture('v2a');native=Native();native.model=obj.model;native.device=torch.device('cpu');native.dtype=torch.float32;native._original_to_pruned_token_id=tokens;native.model.text_model.tokenizer=tokenizer
  row=dict(row_index=0,id='native_bpe',question='Which sound is heard? ### Ä',choices=['Bird song','   ','Running water','Dog barking'],answer='Bird song',gold_slot=0,prompt='Which sound is heard? ### Ä a) Bird song b)  c) Running water d) Dog barking')
  row['prompt']=(row['question'].strip()+''.join(' '+chr(97+j)+') '+c.strip()for j,c in enumerate(row['choices']))).strip()
  for shift,order,view in data.rotations(row):
   d=data.describe(native,view);q=data.query_description(native,view);self.assertEqual(len(q['option_ids'])+52,len(d['fine_regions']));self.assertEqual(d['fine_regions'][-1],'answer');self.assertEqual(q['option_ids'][-3:],[-2]*3)
   for pos,owner in enumerate(q['option_ids'],52):
    if owner>=0:self.assertEqual(d['option_body_ids'][pos],owner)
    if d['option_label_ids'][pos]>=0:self.assertEqual(owner,-2)
  changed=dict(row,answer='Dog barking',gold_slot=3);self.assertEqual(data.query_description(native,row),data.query_description(native,changed))

 def test_native_mono_crop_mask_raw_cache_and_projector_isolation(self):
  from samsone356m_repool_v2_internal_analysis import frontend
  source=common.PACKAGE/'vendor/samsone/data/preprocessing/audio/augmentation/wav_augmentations.py';spec=importlib.util.spec_from_file_location('repool_test_native_wav',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);ToMono,CropOrPad=module.ToMono,module.CropOrPad
  class Raw(torch.nn.Module):
   calls=0
   def forward(self,features):
    self.calls+=1;raw=features['input_features'].mean()*torch.ones(1,1500,384)+torch.arange(1500)[None,:,None]*.001;return(raw,)
  class Encoder(torch.nn.Module):
   def __init__(self):super().__init__();self.encoder=Raw()
   def forward(self,f):return self.encoder(f)[0].reshape(1,50,30,384).mean(2),torch.ones(1,50,dtype=torch.long)
  obj,p,mask,row,d,q,ctx=fixture('v2a');obj.model.audio_encoder=Encoder();obj.to_mono=ToMono();obj.crop_or_pad=CropOrPad(480000);obj.feature_extractor=lambda wave,mask:dict(input_features=wave,attention_mask=mask)
  with tempfile.TemporaryDirectory()as temp:
   root=Path(temp);path=root/'audio.bin';path.write_bytes(b'encoded fixture');meta=[dict(valid_samples=1007,header_estimated_valid_samples=1008,encoded_sha256=common.file_sha(path))];a=types.SimpleNamespace(output_root=root/'out')
   waveform=torch.stack([torch.ones(1007),torch.zeros(1007)])
   with patch.object(data,'audio_path',return_value=path),patch.object(frontend.audio,'load_audio',return_value=waveform):
    fe=frontend.Frontend(obj,a,meta);x,c,au=fe.encode_row(row);self.assertEqual(au['valid_samples'],1007);self.assertEqual(int(c['valid'].sum()),4);self.assertEqual(obj.model.audio_encoder.encoder.calls,1)
    y,cc,aa=fe.encode_row(row);self.assertTrue(aa['encoder_reused']);torch.testing.assert_close(x,y)
    with torch.no_grad():obj.model.projector.linear1.weight.add_(.1)
    fe2=frontend.Frontend(obj,a,meta);z,_,az=fe2.encode_row(row);self.assertTrue(az['encoder_reused']);self.assertFalse(az['projector_reused']);self.assertEqual(obj.model.audio_encoder.encoder.calls,1)

 def test_actual_bash_preview_help_and_no_remote_assets(self):
  import subprocess
  bash=Path('C:/Program Files/Git/bin/bash.exe')
  if not bash.exists():
   import shutil
   bash=Path(shutil.which('bash'))
  package=config.PACKAGE
  with tempfile.TemporaryDirectory()as temp:
   folder=Path(temp);profile=folder/'etc/profile.d';profile.mkdir(parents=True);python=sys.executable.replace('\\','/')
   (profile/'conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{python}" "$@"; }}\n',encoding='utf-8')
   env={**os.environ,'RSMOL_CONDA_BASE':folder.as_posix(),'PYTHONPATH':os.pathsep.join(sys.path),'MSYS_NO_PATHCONV':'1'}
   wrapper=package.parent/('run_'+config.NAME+'_3090.sh');r=subprocess.run([str(bash),str(wrapper),'main','--check-args','--output-root',str(folder/'space root')],capture_output=True,text=True,env=env);self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(json.loads(r.stdout)['gpu_jobs'],6)
   for module in ('submit','preflight','worker','pack','summarize'):
    r=subprocess.run([str(bash),str(package/'run.sh'),module,'--help'],capture_output=True,text=True,env=env);self.assertEqual(r.returncode,0,r.stderr)

 def test_real_worker_main_restore_resume_and_complete_reuse(self):
  from samsone356m_repool_v2_internal_analysis import frontend
  obj,p,mask,row,d,q,ctx=fixture('v2c');rows=[dict(copy.deepcopy(row),row_index=i,id='row_'+str(i))for i in range(1000)];views=[]
  for r in rows:views.append([dict(shift=s,order=order,description=d,query=q)for s,order,_ in data.rotations(r)])
  class FE:
   def __init__(self,*args):pass
   def encode_row(self,r):return p[:,1:51].clone(),ctx,dict(fixture_audio=True)
   def prefix(self,projected,description):return p.clone(),mask.clone()
  with tempfile.TemporaryDirectory()as temp:
   folder=Path(temp);audio=folder/'fixture.bin';audio.write_bytes(b'fixture encoded');sha=common.file_sha(audio)
   plan=[dict(row_index=i,restore_selected=i%3==0 and i<900,query_donor_row=None if i%2 else(i+1)%1000,donor_row=(i+1)%1000,query_eligibility='fixture',encoded_sha256=sha)for i in range(1000)]
   plan=dict(rows=plan,restore_rows=[i for i,m in enumerate(plan)if m['restore_selected']])
   bindings=dict(catalog=common.sha(rows),views=common.sha(views),plan=common.sha(plan),checkpoint='fixture-checkpoint',assets='fixture-assets',source=config.source_identity());admitted=dict(binding_hash=common.sha(bindings),bindings=bindings)
   a=config.resolve(config.parser().parse_args(['--task','v2c_mmar_main','--smoke-rows','2','--output-root',str(folder/'outputs')]))
   calls=[];original=engine.Engine.collect
   def interrupted(e,*args,**kwargs):
    calls.append(args[2]['row_index'])
    if args[2]['row_index']==3:raise RuntimeError('fixture interruption after one durable row')
    return original(e,*args,**kwargs)
   def admission(*_):return obj,rows,views,plan,admitted
   with patch.object(preflight,'admission',side_effect=admission),patch.object(frontend,'Frontend',FE),patch.object(data,'audio_path',return_value=audio),patch.object(engine.Engine,'collect',new=interrupted):
    with self.assertRaises(RuntimeError):worker.run(a,dict(name='CPU fixture'),'cpu')
   self.assertEqual(util.read(a.output_dir/'analysis_report.json')['rows_completed'],1)
   with patch.object(preflight,'admission',side_effect=admission),patch.object(frontend,'Frontend',FE),patch.object(data,'audio_path',return_value=audio):worker.run(a,dict(name='CPU fixture'),'cpu')
   self.assertEqual(util.read(a.output_dir/'analysis_report.json')['status'],'SMOKE_PASS');mainpath=a.output_dir
   with patch.object(preflight,'admission',side_effect=admission),patch.object(frontend,'Frontend',FE),patch.object(data,'audio_path',return_value=audio),patch.object(engine.Engine,'collect',side_effect=AssertionError('must not rerun')):worker.run(a,dict(name='CPU fixture'),'cpu')
   r=config.resolve(config.parser().parse_args(['--task','v2c_mmar_restore','--smoke-rows','2','--output-root',str(folder/'outputs')]))
   with patch.object(preflight,'admission',side_effect=admission),patch.object(frontend,'Frontend',FE),patch.object(data,'audio_path',return_value=audio):worker.run(r,dict(name='CPU fixture'),'cpu')
   report=util.read(r.output_dir/'analysis_report.json');self.assertEqual(report['status'],'SMOKE_PASS');self.assertEqual(report['rows_completed'],2)
   raw=[json.loads(l)for l in (r.output_dir/'questions.jsonl').read_text(encoding='utf-8').splitlines()];self.assertEqual([x['row_index']for x in raw],[0,3]);self.assertTrue(all(x['views']['r00']['audit']['validation']['main_endpoint_parity']['Full']['candidate_argmax_equal']for x in raw))
   # A good smoke is still never packable as full1000.
   with self.assertRaises(ValueError):storage.complete(mainpath,'v2c_mmar_main')
 def test_submit_cpu_failure_preview_and_preflight_only_never_submit(self):
  with tempfile.TemporaryDirectory()as temp:
   folder=Path(temp);root=folder/'outputs';args=['main','--output-root',str(root)]
   with patch.object(submit,'admit',return_value=dict(status='FAILED',error='fixture missing target')),patch.object(submit.subprocess,'run',side_effect=AssertionError('no vc')),patch.object(config,'source_identity',return_value='source'),patch.object(common,'ROOT',folder/'code'),patch('sys.stdout',new=io.StringIO()):
    self.assertEqual(submit.main(args),1)
   with patch.object(submit,'admit',return_value=dict(status='READY_FOR_GPU',binding_hash='binding')),patch.object(submit.subprocess,'run',side_effect=AssertionError('no vc')),patch.object(config,'source_identity',return_value='source'),patch.object(common,'ROOT',folder/'code'),patch('sys.stdout',new=io.StringIO()):
    self.assertEqual(submit.main([*args,'--preflight-only']),0)
   with patch.object(submit,'admit',side_effect=AssertionError('preview no admission')),patch.object(submit.subprocess,'run',side_effect=AssertionError('no subprocess')),patch('sys.stdout',new=io.StringIO())as output:self.assertEqual(submit.main([*args,'--check-args']),0)
   self.assertEqual(json.loads(output.getvalue())['gpu_jobs'],6)
   command=submit.command('v2a_mmar_main',folder/'space dir/admission.json','tag');self.assertEqual([command[command.index(k)+1]for k in ('-p','-g','-c','-m','-n')],['pdgpu-3090','1','8','32G','1'])
 def test_prepare_plan_actual_lengths_and_gold_blind_query_eligibility(self):
  obj,*_=fixture('v2a');obj.to_mono=lambda x,m:(x,m);obj.crop_or_pad=lambda x,m:(x,m)
  rows=[dict(row_index=i,id='fixture'+str(i),question='question'+str(i),choices=['a','b','c','d'],answer='c',gold_slot=2,prompt='q '+str(i),task='sound',difficulty='medium',audio_relative=str(i),official_record={})for i in range(1000)]
  from samsone356m_mesh_second_loop import frontend as oldfrontend
  with tempfile.TemporaryDirectory()as temp:
   a=types.SimpleNamespace(plan_json=Path(temp)/'plan.json');wave=torch.zeros(1,999)
   meta=dict(encoded_sha256='same',encoded_bytes=10,source_frames=1000,source_rate=16000,source_channels=1,valid_samples=1000)
   def inspect(path):return dict(meta,encoded_sha256='bytes_'+str(path))
   with patch.object(data,'audio_path',side_effect=lambda a,r:Path(r['audio_relative'])),patch.object(oldfrontend,'inspect_audio',side_effect=inspect),patch.object(data.audio,'load_audio',return_value=wave),patch.object(data,'source_key',side_effect=lambda r:r['id']):doc=data.prepare_plan(a,rows,obj)
   self.assertEqual(len(doc['restore_rows']),300);self.assertTrue(all(m['valid_samples']==999 and m['header_estimated_valid_samples']==1000 for m in doc['rows']));self.assertTrue(all(m['query_donor_row']is not None for m in doc['rows']));data.verify(rows,doc['rows'])
   changed=copy.deepcopy(doc['rows']);changed[0]['source_fold']=(changed[0]['source_fold']+1)%5
   with self.assertRaises(ValueError):data.verify(rows,changed)

if __name__=='__main__':unittest.main()
