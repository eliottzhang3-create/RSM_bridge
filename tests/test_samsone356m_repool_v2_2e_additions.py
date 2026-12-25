"""Independent equations, exact reuse, attribution and cross-epoch fixtures."""
import copy,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from samsone_stage1 import common
from test_samsone356m_repool_v2_2e_analysis import fixture,get
from samsone356m_repool_v2_2e_analysis import additions,branch,config,cross_analysis as ca,reference,util,engine,reuse4e,statistics,storage

class AdditionsTests(unittest.TestCase):
 def test_option_mismatch_and_joint_independent_equations(self):
  _,e,state,normal,*_=get('v2a');info=normal['fusion'][0];b=info['beta'];p=info['distributions'];mapping=[0,2,3,4,1]
  with torch.inference_mode():
   original,_=branch.compose(e.module,normal,'v2a');weights,audit=additions.option_weights(normal,1)
   expected=sum(b[r,:,:,None]*p[mapping[r]]for r in range(len(mapping)))
   torch.testing.assert_close(weights[0],expected);self.assertEqual(audit[0]['mapping'],mapping)
   changed,proof=additions.run(e.module,normal,'Option-Mismatch-1','fixture',original)
   self.assertGreater(float((changed-original).norm()),1e-6);self.assertTrue(proof['gate_fixed']);self.assertTrue(proof['question_fixed'])
   for shift in range(1,4):
    jw,_=additions.option_weights(normal,shift,True);torch.testing.assert_close(jw,normal['weights'],atol=1e-7,rtol=2e-6)
   joint,_=additions.run(e.module,normal,'Option-Joint-1','fixture',original)
   # Reordered FP32 sums followed by nonlinear P2 differ at cancellation sites.
   self.assertLess(float((joint-original).abs().max()),1e-6);self.assertLess(float((joint-original).norm()/original.norm()),2e-5)
   matched,proof=additions.run(e.module,normal,'Option-Mismatch-1-NormMatched','fixture',original);torch.testing.assert_close(matched.norm(),original.norm(),atol=1e-7,rtol=2e-6)
   uniform=copy.copy(normal);ui=copy.copy(info);ui['beta']=info['prior'][:,None,None].expand_as(b);uniform['fusion']=[ui];uniform['weights']=(ui['beta'][...,None]*p).sum(0)[None]
   uw,_=additions.option_weights(uniform,1);torch.testing.assert_close(uw,uniform['weights'],atol=1e-7,rtol=2e-6)
 def test_timing_postP2_factorial_same_mapping_and_invariants(self):
  _,e,_,normal,*_=get('v2a')
  with torch.inference_mode():
   full,parts=branch.compose(e.module,normal,'v2a');ungated=e.module.gamma_logit.sigmoid()*parts['difference'];gate=normal['gate'];key='a_key'
   for seed in config.SEEDS:
    sg,mp=branch.shuffle_gate(gate,normal['counts'],key,seed);ix=torch.tensor(mp[0]);self.assertTrue(torch.equal(normal['counts'][0],normal['counts'][0,ix]))
    gd,_=branch.intervention(e.module,normal,'v2a',f'Shuffle-Gate-{seed}',key,full)
    dd,da=additions.run(e.module,normal,f'Time-Detail-{seed}',key,full);ed,ea=additions.run(e.module,normal,f'Time-Entire-{seed}',key,full)
    torch.testing.assert_close(gd,sg[...,None]*ungated);torch.testing.assert_close(dd,gate[...,None]*ungated[:,ix]);torch.testing.assert_close(ed,full[:,ix]);self.assertEqual(da['permutation'],ea['permutation']);self.assertTrue(da['post_P2'])
    torch.testing.assert_close(ed.sum(1),full.sum(1),atol=3e-7,rtol=1e-5);torch.testing.assert_close(ed.norm(),full.norm(),atol=1e-7,rtol=2e-6)
    self.assertGreater(float((ed-full).norm()),1e-5)
 def test_support_and_content_alignment_ignore_gold(self):
  _,e,_,normal,p,mask,row,d,q,ctx=get('v2a');qr=torch.tensor([-2]*52+q['option_ids']);out=additions.fusion_diagnostics(normal,qr,[2,3,0,1]);regions=out[0]['regions']
  self.assertEqual([x['original_content_region']for x in regions],[-1,2,3,0,1]);self.assertEqual([x['query_tokens']for x in regions],[4,2,2,2,2]);self.assertGreater(out[0]['gate_std'],0)
  no=dict(row,choices=['a','   ','Ä','b']);self.assertEqual(config.query_support(no),[0,3]);self.assertEqual(config.paired_conditions(2),['Option-Mismatch-1','Option-Mismatch-1-NormMatched','Option-Joint-1'])
 def test_longitudinal_actual_real32_inventory_and_geometry(self):
  obj,p,mask,row,d,q,ctx=fixture('v2a');e=engine.Engine(obj,'v2a')
  result,audit,arrays,cache=e.collect(p,mask,row,d,q,ctx,ctx,None,[0,1,2,3],0,True,panel='longitudinal')
  self.assertEqual(set(result),{'Early','Full','RePool-Off','RePool-Donor'});self.assertIsNone(cache);self.assertTrue(arrays);self.assertIn('native_same_input',audit['projector_output_offsets']);self.assertEqual(len(audit['layers']),8)
 def test_exact_step_target_separation(self):
  tasks=['v2a_mmar_main','v2a_mmar_longitudinal','mesh_mmar_reference']
  resolved=[config.resolve(config.parser().parse_args(['--task',t]))for t in tasks]
  self.assertEqual([a.checkpoint.name for a in resolved],['model--step-4264.ckpt','model--step-8528.ckpt','model--step-4264.ckpt'])
  self.assertEqual([config.task_spec(t)['schema']for t in tasks],[505,505,495]);self.assertNotEqual(resolved[0].output_dir,resolved[1].output_dir)

class AnalysisTests(unittest.TestCase):
 def test_rowwise_decompositions_and_zero_effect(self):
  rng=np.random.default_rng(17);v=[rng.normal(size=1000)for _ in range(5)];p=ca.decomposition(*v)
  np.testing.assert_allclose(p['total'],p['early_exit']+p['no_branch_second_round']+p['inference_RePool'],atol=2e-15)
  t=ca.training_decomposition(*v[:4]);np.testing.assert_allclose(t['total'],t['retained_off']+t['branch_marginal_change'],atol=2e-15)
  z=ca.decomposition(*[v[0]]*5);self.assertTrue(all(np.all(x==0)for x in z.values()))
 def test_competitor_is_fixed_and_never_gold_across_epochs(self):
  cat=[dict(choices=['a','b','c'],gold_slot=0)];old=dict(row_index=0,decisions={f'r00/{c}':dict(content_aligned_logits=z)for c,z in [('Early',[1,5,4]),('RePool-Off',[1,3,6]),('Full',[7,5,9]),('RePool-Donor',[1,8,4])]})
  new=copy.deepcopy(old);new['decisions']['r00/Early']['content_aligned_logits']=[9,0,99];new['decisions']['r00/Full']['content_aligned_logits']=[3,50,5]
  values,anchors=ca.fixed_competition([old],cat,[new]);self.assertEqual([a['competitor_original_slot']for a in anchors],[1,2]);self.assertEqual(values['Early']['Full_minus_Off'][0],-45);self.assertEqual(values['RePool-Off']['Full_minus_Off'][0],3)
 def test_groups_and_selected_case_checks_are_descriptive(self):
  row=dict(row_index=0,decisions={'r00/Early':dict(content_aligned_logits=[1,1,0],correct_rank=2)})
  bins,cuts,ranks=ca.groups([row],[{}]);self.assertEqual(ranks[0],2);self.assertTrue(np.all(cuts==0))
  a=dict(row_index=0,decisions={f'r00/{c}':dict(correct=(c not in('RePool-Off','RePool-Donor')))for c in ['Early','Full','RePool-Off','RePool-Donor',*[f'Shuffle-Gate-{s}'for s in config.SEEDS]]})
  m=dict(row_index=0,decisions={'r00/Full':dict(correct=False)})
  counts,cases=ca.cases([a],[m],[dict(id='x',choices=['a'])]);self.assertEqual(counts['Mwrong_Acorrect'],1);self.assertTrue(cases[0]['early_correct']);self.assertTrue(cases[0]['off_reverts_to_error']);self.assertEqual(cases[0]['shuffle_gate_error_count'],0)

class ReuseTests(unittest.TestCase):
 def test_cpu_reference_import_complete1000_never_runs_transformer(self):
  import types
  from samsone356m_repool_v2_2e_analysis import frontend,preflight
  from samsone356m_internal_common import engine as base_engine
  from samsone356m_internal_common.engine import record
  from samsone356m_mesh_mmar_analysis.frontend import tensor_sha
  obj,p,mask,row,d,q,ctx=fixture('v2a');cat=[dict(row,row_index=i,id='import_'+str(i))for i in range(1000)]
  views=[[dict(shift=s,order=[0,1,2,3][s:]+[0,1,2,3][:s],description=d,query=q)for s in range(4)]for i in range(1000)]
  provenance=dict(waveform='wave',mask='mask',features='features',valid_samples=1007,projected_sha='projected',encoder_sha='encoder',projector_sha='projector')
  oldprovenance=dict(processed_waveform='wave',processed_mask='mask',features='features',valid_samples=1007,projected_sha256='projected',encoder_sha256='encoder',projector_sha256='projector',silence=False)
  class FE:
   def __init__(self,*args):pass
   def encode_row(self,r):return p[:,1:51],ctx,provenance
   def prefix(self,*args):return p,mask
  with tempfile.TemporaryDirectory()as temp:
   root=Path(temp);audio=root/'encoded';audio.write_bytes(b'explicit encoded fixture');sha=common.file_sha(audio);legacy=root/'legacy';legacy.mkdir()
   plan=dict(rows=[dict(row_index=i,restore_selected=i<300,query_donor_row=None,donor_row=i^1,source_fold=(i//2)%5,dependency_component=str(i//2),encoded_sha256=sha)for i in range(1000)])
   bindings=dict(catalog=common.sha(cat),views=common.sha(views),plan=common.sha(plan),source=config.source_identity(),checkpoint='fixture',assets='fixture');admitted=dict(bindings=bindings,binding_hash=common.sha(bindings))
   old={}
   for i,r in enumerate(cat):
    ds={};vv={}
    for s in range(4):
     order=views[i][s]['order'];v=dict(r,choices=[r['choices'][j]for j in order],gold_slot=order.index(r['gold_slot']))
     for c in ('Early','Full'):ds[f'r{s:02d}/'+c]=record(torch.arange(32,dtype=torch.float32),v,d,order,c,[28,29,30,31],32 if c=='Early'else 47)
     proof=dict(native_full=dict(max_abs=0.,candidate_argmax_equal=True))if i in(0,1,2,999)and s==0 else{}
     vv[f'r{s:02d}']=dict(order=order,prefix_sha256=tensor_sha(p),description_sha256=common.sha(d),audit=dict(validation=proof))
    old[i]=dict(catalog=r,views=vv,provenance=oldprovenance,decisions=ds,record_sha256='explicit-fixture-record')
   a=config.resolve(config.parser().parse_args(['--task','mesh_mmar_reference','--output-root',str(root/'out'),'--legacy-results-dir',str(legacy)]))
   with patch.object(preflight,'admission',return_value=(obj,cat,views,plan,admitted)),patch.object(frontend,'Frontend',FE),patch.object(reference,'load_legacy',return_value=(old,dict(explicit_fixture=True))),patch.object(base_engine.Engine,'first',side_effect=AssertionError('CPU import cannot run Core')),patch.object(reference.data,'audio_path',return_value=audio),patch('sys.stdout',new=io.StringIO()):
    self.assertEqual(reference.run(a,dict(name='CPU fixture')),0)
    self.assertEqual(reference.run(a,dict(name='CPU fixture')),0)
   cfg,report,records=storage.complete(a.output_dir,a.task);self.assertEqual(report['computed_decisions_this_operation'],0);self.assertEqual(report['reused_decisions_this_operation'],8000);self.assertEqual(len(records),1000)
 def test_full1000_legacy_payload_verification_and_corruption(self):
  from samsone356m_internal_common.engine import record
  from samsone_eval.storage import append_line
  cat=[dict(row_index=i,id=str(i),question='q',choices=['a','b'],prompt='q a) a b) b',answer='a',gold_slot=0,gold_status='unique')for i in range(1000)]
  cfg=dict(task='mesh_correct',model_spec=config.registration('mesh'),bindings=dict(checkpoint='fixture',catalog=common.sha(cat)),protocol=dict(dtype='float32',batch_size=1,amp=False,tf32=False,use_cache=False,exits='Read(M1,Rf(X2)) Read(M2,Rf(X2))'))
  with tempfile.TemporaryDirectory()as temp:
   root=Path(temp);util.write(root/'run_config.json',cfg);util.write(root/'input_catalog.json',cat)
   for i,row in enumerate(cat):
    ds={};views={}
    for s in range(2):
     order=[0,1]if s==0 else[1,0];view=dict(row,choices=[row['choices'][j]for j in order],gold_slot=order.index(0));z=torch.arange(32,dtype=torch.float32)
     for c in ('Early','Full'):ds[f'r{s:02d}/'+c]=record(z,view,dict(candidate_ids=[3,4]),order,c,[28,29,30,31],32 if c=='Early'else 47)
     views[f'r{s:02d}']=dict(order=order,prefix_sha256='fixture-prefix',description_sha256='fixture-BPE',audit=dict(validation={}))
    q=dict(row_index=i,id=row['id'],sample_sha256=common.sha(row),decisions=ds,views=views,input_provenance={});q['record_sha256']=common.sha(q);append_line(root/'questions.jsonl',q)
   report=dict(status='PASS',rows_completed=1000,model_state_unchanged=True,identity_sha256=common.sha(cfg),questions_sha256=common.file_sha(root/'questions.jsonl'),decisions_completed=4000)
   util.write(root/'analysis_report.json',report);rows,receipt=reference.load_legacy(root,'fixture','mmau');self.assertEqual(len(rows),1000);self.assertEqual(receipt['record_count'],1000)
   with self.assertRaises(ValueError):reference.load_legacy(root,'wrong','mmau')
   with(root/'questions.jsonl').open('ab')as stream:stream.write(b'changed')
   with self.assertRaises(ValueError):reference.load_legacy(root,'fixture','mmau')
 def test_4e_import_recomputes_only_projector_diagnostics(self):
  _,e,s,rs,p,mask,row,d,q,ctx=get('v2a')
  with torch.inference_mode():delta,parts=branch.compose(e.module,rs,'v2a')
  provenance=dict(waveform='w',mask='m',features='f',valid_samples=1007,projected_sha='z',encoder_sha='e',projector_sha='p')
  arrays=dict(weights=rs['weights'],window_gate=rs['gate'],valid_counts=rs['counts'],router_probabilities=torch.ones(6,p.shape[1],5)/5,injection_norm=delta.norm(dim=-1))
  with tempfile.TemporaryDirectory()as temp:
   root=Path(temp);artifact=util.save_arrays(root/'compact.npz',arrays);artifact['relative']='compact.npz'
   old=dict(catalog=row,provenance=provenance,donor_frontend=provenance,views={'r00':dict(prefix_sha256='prefix',description_sha256=common.sha(d),audit=dict(validation={}))},decisions={'r00/'+c:dict(content_aligned_logits=[1.,2.,3.,4.])for c in ('Early','Full','RePool-Off','RePool-Donor')},artifacts=[artifact],record_sha256='receipt')
   source=dict(rows={0:old},directory=root,receipt=dict(source_binding='old-binding'))
   out=reuse4e.take(source,0,row,d,'prefix',provenance,provenance,0,e.module,e.instance_projector,ctx)
   self.assertIsNotNone(out);self.assertIn('native_same_input',out[1]['projector_output_offsets']);self.assertIsNone(out[3]);self.assertEqual(set(out[0]),{'Early','Full','RePool-Off','RePool-Donor'})
   self.assertIsNone(reuse4e.take(source,0,row,d,'changed',provenance,provenance,0,e.module,e.instance_projector,ctx))
 def test_exact_frontend_prefix_and_catalog_required_for_reuse(self):
  row=dict(id='i',question='q',choices=['a','b'],answer='a',prompt='q a) a b) b',gold_slot=0);d=dict(candidate_ids=[1,2]);p=dict(waveform='w',mask='m',features='f',valid_samples=300,projected_sha='z',encoder_sha='e',projector_sha='p')
  old=dict(catalog=row,views={'r00':dict(prefix_sha256='prefix',description_sha256=common.sha(d))},provenance=dict(processed_waveform='w',processed_mask='m',features='f',valid_samples=300,projected_sha256='z',encoder_sha256='e',projector_sha256='p',silence=False))
  self.assertTrue(reference.compatible(old,row,d,'prefix',p,0)[0]);self.assertFalse(reference.compatible(old,row,d,'changed',p,0)[0]);self.assertFalse(reference.compatible(old,row,d,'prefix',dict(p,valid_samples=301),0)[0]);self.assertFalse(reference.compatible(old,dict(row,answer='b'),d,'prefix',p,0)[0])

class CrossWorkflowTests(unittest.TestCase):
 def test_complete1000_cross_analysis_calibration_and_shared_anchors(self):
  from samsone356m_internal_common.engine import record
  cat=[dict(row_index=i,id='c'+str(i),question='q',choices=['a','b'],answer='a'if i%3 else'b',gold_slot=0 if i%3 else 1,gold_status='unique',prompt='q a) a b) b')for i in range(1000)]
  plan=[dict(source_fold=(i//2)%5,dependency_component=str(i//2))for i in range(1000)];aa=[];mm=[];a4=[]
  for i,row in enumerate(cat):
   collections=[]
   for model in ('A','M','A4'):
    ds={}
    for s in range(2):
     order=[0,1]if s==0 else[1,0];view=dict(row,choices=[row['choices'][j]for j in order],gold_slot=order.index(row['gold_slot']))
     names=('Early','Full')if model=='M'else('Early','Full','RePool-Off','RePool-Donor',*[f'Shuffle-Gate-{x}'for x in config.SEEDS])
     for c in names:
      # Explicit scientific fixture: modest changes, genuine held-out T fitting.
      logits=torch.zeros(32);logits[3]=1.+((i%7)-3)*.2+(.3 if c=='Full'and model=='A'else 0);logits[4]=.5
      ds[f'r{s:02d}/'+c]=record(logits,view,dict(candidate_ids=[3,4]),order,c,[28,29,30,31],32 if c=='Early'else 47)
    collections.append(dict(row_index=i,id=row['id'],decisions=ds,views={'r00':{'audit':{}},'r01':{'audit':{}}}))
   aa.append(collections[0]);mm.append(collections[1]);a4.append(collections[2])
  cfg=dict(binding_hash='fixture_binding',bindings=dict(catalog='same',views='same',plan='same'));sources={'v2a_mmar_main':aa,'mesh_mmar_reference':mm,'v2a_mmar_longitudinal':a4}
  with patch.object(ca,'aligned',side_effect=lambda root,task,expected=None:(cfg,cat,plan,sources[task])):
   report=ca.analyse(Path('explicit_fixture'), 'mmar',100)
  self.assertEqual(len(report['tables']),20);self.assertEqual(len(report['decomposition']),24);self.assertEqual(len(report['training_decomposition']),18)
  self.assertEqual(sum(report['selected_case_groups'].values()),1000);self.assertEqual(len(report['difficulty']),30);self.assertTrue(report['competitor_anchors']);self.assertFalse(report['training_seed_uncertainty'])
  for scope in ('original','balanced'):
   for metric in ('correct','raw_nll','FullT_nll'):
    parts={r['term']:r['mean']for r in report['decomposition']if r['scope']==scope and r['metric']==metric}
    self.assertAlmostEqual(parts['total'],parts['early_exit']+parts['no_branch_second_round']+parts['inference_RePool'],places=12)

if __name__=='__main__':unittest.main()
