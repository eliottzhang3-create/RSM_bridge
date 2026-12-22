"""Real tiny native32/43/47 trajectories and WAVs; production assets not loaded."""
import contextlib,copy,importlib,io,json,subprocess,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from samsone356m_mesh_region_strength import config,data,engine,frontend,reuse,storage,preflight,submit,pack,worker

def tiny(variant='l1424',backend='sdpa',public=False):
 if public:
  from test_samsone356m_adqa_eval import native_public
  obj=native_public('original')
 else:
  from test_samsone356m_eval import instance
  obj=instance(backend)
 lm=obj.model.text_model.model;lm.config.use_cache=False;lm.generation_config.use_cache=False;lm.config.max_position_embeddings=8192;lm.set_attn_implementation(backend)
 package='samsone356m_mesh_l14_24x2_stage2_from_released' if variant=='l1424' else 'samsone356m_mesh_l14_28x2_stage2_from_released'
 importlib.import_module(package+'.recurrent').install(lm)
 with torch.no_grad():
  for r in lm.model.routers.values():r.weight.normal_(0,.15);r.bias.normal_(0,.15)
 obj.model.eval().requires_grad_(False)
 return obj,engine.Engine(obj,variant)
def inputs():
 groups=['sep1','audio','audio','sep2','question','options','options','answer','answer','answer','format']
 row=dict(row_index=0,id='tiny',choices=['one','two','three','four'],gold_slot=1)
 # Final position must be the readout and belongs to Answer.
 groups[-1],groups[-2]=groups[-2],groups[-1]
 return torch.randn(1,len(groups),16),torch.ones(1,len(groups),dtype=torch.long),row,dict(candidate_ids=[3,4,5,6],fine_regions=groups)
class EmptyPrior:
 identity={'status':'TEST_NO_PRIOR','sources':{}}
 def get(self,*args):return None
 def verify_audio(self,*args):pass
 def verify_prefix(self,*args):pass
class Numerics(unittest.TestCase):
 def test_two_models_backends_native_and_independent_early_all_grids(self):
  for variant in config.MODELS:
   for backend in ('eager','sdpa'):
    obj,e=tiny(variant,backend);p,m,row,d=inputs();before={n:t.clone() for n,t in obj.model.state_dict().items()}
    out,audit=e.collect(p,m,row,d,list(range(4)),verify=True)
    self.assertEqual(len(out),16 if variant=='l1424' else 14)
    self.assertEqual(audit['validation']['native_full']['max_abs'],0)
    with torch.inference_mode():
     e.prepare(p,m);slots=[p,*[torch.zeros_like(p) for _ in range(4)]];value=e.blocks(p,range(13));h=value
     for t in range(2):
      query=h;value=h if t==0 else e.blocks(query,range(13,e.stop))
      w=e.core.routers[('write_pre','write_0')[t]](query).softmax(-1);r=e.core.routers[('read_pre','read_0')[t]](query).softmax(-1)
      slots=[s+w[:,:,b:b+1]*value for b,s in enumerate(slots)];h=sum(r[:,:,b:b+1]*s for b,s in enumerate(slots))
     r=e.core.routers['read_final'](h).softmax(-1);he=sum(r[:,:,b:b+1]*s for b,s in enumerate(slots));z=e.coda(he)
     torch.testing.assert_close(torch.tensor(out['early']['candidate_logits']),z[d['candidate_ids']],atol=3e-6,rtol=2e-5)
    self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in before.items()))
    self.assertTrue(all(not v._forward_hooks and not v._forward_pre_hooks for v in obj.model.modules()))
 def test_exact_region_lambda_formula_true_early_distinct_and_single_trunk(self):
  for variant in config.MODELS:
   _,e=tiny(variant);p,m,row,d=inputs();captured=[];coda=e.coda
   def observe(h):captured.append(h.clone());return coda(h)
   with patch.object(e,'coda',side_effect=observe):out,audit=e.collect(p,m,row,d,list(range(4)))
   hf,he=captured[:2]
   for i,(name,meta) in enumerate(config.conditions(variant).items()):
    if name in ('full','early'):continue
    sel=e.select(d,meta['region']);expected=he if meta['lambda_value']==0 else he+meta['lambda_value']*(hf-he)
    self.assertTrue(torch.equal(captured[i][:,sel],expected[:,sel]));self.assertTrue(torch.equal(captured[i][:,~sel],hf[:,~sel]))
    self.assertEqual(out[name]['trajectory']['branch_layers'],list(range(e.stop,32)))
   self.assertEqual(len(audit['normal_trunk']['layer_trace']),13+2*(e.stop-13))
   self.assertFalse(torch.equal(captured[list(out).index('options_answer/lambda_0')],he))
   self.assertEqual(audit['interventions']['answer/lambda_0']['effective_increment_norm']['max'],0)
 def test_endpoint_reuse_no_extra_Coda_and_mismatch_is_diagnostic(self):
  _,e=tiny();p,m,row,d=inputs();order=[2,3,0,1];row=dict(row,gold_slot=3)
  clean,_=e.collect(p,m,row,d,order)
  class Prior:
   def get(self,index,shift,audio,name):
    if name not in ('full','early','options/lambda_0'):return None
    v=copy.deepcopy(clean[name]);v['candidate_logits']=[z+1 for z in v['candidate_logits']]
    v['reuse_provenance']=dict(source='fixture',condition=name,row_record_sha256='row',questions_sha256='questions',run_config_sha256='cfg',checkpoint_sha256='ckpt',source_sha256='source');return v
  count=[];original=e.coda
  def observe(h):count.append(1);return original(h)
  with patch.object(e,'coda',side_effect=observe):out,audit=e.collect(p,m,row,d,order,Prior())
  self.assertEqual(len(count),13);self.assertEqual(sum(v['provenance']['kind']=='reused' for v in out.values()),3)
  out,audit=e.collect(p,m,row,d,order,Prior(),verify=True)
  self.assertGreater(audit['reuse_checks']['full']['max_abs'],.9)
  self.assertEqual(out['full']['content_aligned_logits'],[out['full']['candidate_logits'][order.index(j)] for j in range(4)])
 def test_diagnostics_readout_region_actual_RMSNorm_and_finite_guards(self):
  _,e=tiny();p,m,row,d=inputs();out,audit=e.collect(p,m,row,d,list(range(4)))
  self.assertEqual(audit['regions']['readout']['positions'],[len(d['fine_regions'])-1])
  for name,v in audit['interventions'].items():
   self.assertEqual(v['first_Coda_layer'],25);self.assertEqual(v['RMSNorm_eps'],e.core.layers[24].input_layernorm.variance_epsilon)
   self.assertTrue(v['post_RMSNorm_cosine_to_full']['min']>=-1 and v['post_RMSNorm_cosine_to_full']['max']<=1)
  bad=p.clone();bad[0,0,0]=float('nan')
  with self.assertRaises(ValueError):e.collect(bad,m,row,d,list(range(4)))
  obj,_=tiny('l1428')
  with self.assertRaises(ValueError):engine.Engine(obj,'l1424')

class Inputs(unittest.TestCase):
 def test_full_MMARR1000_cyclic_BPE_coverage_counts_and_GTblind(self):
  obj,_=tiny(public=True);a=types.SimpleNamespace(metadata_json=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'),audio_root=Path('absent'))
  rows,_=data.catalog(a);views=0
  for row in rows:
   for shift,order,view in data.rotations(row):
    d=data.describe(obj,view);self.assertEqual(d['fine_regions'][-1],'answer');self.assertEqual(d['fine_regions'][0],'sep1');self.assertEqual(d['fine_regions'][51],'sep2')
    blind=dict(view,gold_slot=None,answer='UNUSED_GT');self.assertEqual(data.describe(obj,blind),d);views+=1
  self.assertEqual(views,3653)
  self.assertEqual(sum(len(config.inventory(t,r)) for t in config.TASKS for r in rows),328770)
  planpath=next((Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis\l1424_returned')/'joint_mesh').glob('*/step-4264/audio_plan.json'))
  a.audio_plan_json=planpath;a.prior24_root=Path('absent');self.assertEqual(config.sha(data.prepare_plan(a,rows)),config.CANONICAL_PLAN_SHA)
  with patch.object(config,'CANONICAL_PLAN_SHA', 'wrong'):
   with self.assertRaises(ValueError):data.prepare_plan(a,rows)
 def test_actual_historical_results_reuse_mappings_source_and_corruption(self):
  work=Path(r'C:\Xlance\assets\InnerAnalysis\SamsoneMESHanalysis');total=0
  for variant,root,task in [('l1424',work/'l1424_returned','joint_mesh'),('l1428',work/'second_loop_returned','s2only')]:
   folder=next((root/task).glob('*/step-4264'));cfg=json.loads((folder/'run_config.json').read_text(encoding='utf-8'));rows=json.loads((folder/'input_catalog.json').read_text(encoding='utf-8'));descriptions=json.loads((folder/'prompts.json').read_text(encoding='utf-8'))
   if variant=='l1428':
    newer=json.loads(next((work/'l1424_returned/joint_mesh').glob('*/step-4264/prompts.json')).read_text(encoding='utf-8'));self.assertEqual([reuse.strip_fine(d) for d in newer],descriptions);descriptions=newer
   a=types.SimpleNamespace(variant=variant,no_result_reuse=False,prior24_root=work/'l1424_returned',prior28_root=work/'second_loop_returned')
   prior=reuse.Prior(a,rows,descriptions,cfg['bindings'])
   self.assertEqual(prior.identity['status'],'MATCHING_PASS_RESULTS')
   count=0
   for row in rows:
    for audio in ('correct','silence','donor'):
     for shift,order,view in data.rotations(row):
      for name in config.conditions(variant):
       value=prior.get(row['row_index'],shift,audio,name)
       if value is not None:
        storage.validate_decision(value,row,order);count+=1
   self.assertEqual(count,23918 if variant=='l1424' else 11306);total+=count
   with self.assertRaises(ValueError):reuse.Prior(a,rows,descriptions,dict(cfg['bindings'],checkpoint='wrong'))
   if variant=='l1424':
    meta=prior.records['joint_mesh'][0]['input_provenance']['correct'];prior.verify_audio(0,'correct',meta)
    with self.assertRaises(ValueError):prior.verify_audio(0,'correct',dict(meta,encoded_sha256='wrong'))
   prefix=prior.records['joint_mesh'][0]['audit']['views']['correct/r00']['prefix_sha256'] if variant=='l1424' else prior.records['s2only'][0]['views']['clean']['prefix_sha256']
   prior.verify_prefix(0,0,'correct',prefix)
   with self.assertRaises(ValueError):prior.verify_prefix(0,0,'correct','changed')
  self.assertEqual(total,35224)
 def test_prior_frontend_cache_readonly_and_projector_isolation_real_WAV(self):
  import soundfile as sf,numpy as np
  from samsone356m_mesh_l1424_mechanisms.frontend import Frontend as Old
  from samsone356m_mesh_second_loop.frontend import inspect_audio
  obj,_=tiny(public=True)
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);wav=root/'stereo.wav';sf.write(wav,np.stack([np.sin(np.arange(8001)/31),np.cos(np.arange(8001)/33)],1),22050,subtype='PCM_16');meta=inspect_audio(wav)
   prior=root/'prior';old=Old(obj,prior);expected,aa=old.audio(wav,meta);silent,sa=old.audio(wav,meta,True)
   before={p.relative_to(prior):p.read_bytes() for p in prior.rglob('*') if p.is_file()}
   a=types.SimpleNamespace(output_root=root/'new',prior24_root=prior);front=frontend.Frontend(obj,a)
   with patch.object(front.instance.model.audio_encoder,'forward',side_effect=AssertionError('encoder rerun')):
    value,v=front.audio(wav,meta);silence,s=front.audio(wav,meta,True)
   self.assertTrue(torch.equal(value,expected));self.assertTrue(torch.equal(silence,silent));self.assertTrue(v['projector_cache_reused']);self.assertEqual(v['processed_mask'],s['processed_mask'])
   with torch.no_grad():next(obj.model.projector.parameters()).add_(.01)
   front2=frontend.Frontend(obj,a);value,v=front2.audio(wav,meta);self.assertTrue(v['encoder_cache_reused']);self.assertFalse(v['projector_cache_reused']);self.assertFalse(torch.equal(value,expected))
   self.assertEqual(before,{p.relative_to(prior):p.read_bytes() for p in prior.rglob('*') if p.is_file()})
   (prior/'_frontend_cache/encoder'/aa['encoder_identity_sha256']/'values.npz').write_bytes(b'bad')
   with self.assertRaises(ValueError):front.audio(wav,meta)

class Entries(unittest.TestCase):
 def test_six_independent_tasks_and_two_CPU_models_released_before_vc(self):
  events=[]
  def admitted(job,path):
   events.append('released_'+job.variant)
   return dict(status='READY_FOR_GPU',prepared_audio_plan=[],bindings={k:'shared' if k in ('catalog','prompts','rotations','audio_plan') else job.variant+k for k in config.BINDINGS})
  def vc(*args,**kw):events.append('vc');return types.SimpleNamespace(returncode=0,stdout='mockjob',stderr='')
  with tempfile.TemporaryDirectory() as temp,patch.object(config,'root',return_value=Path(temp)),patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch.object(submit,'admit',side_effect=admitted),patch.object(subprocess,'run',side_effect=vc):
   with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all']),0)
   self.assertEqual(events,['released_l1424','released_l1428',*['vc']*6]);events.clear()
   with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all','--preflight-only']),0)
   self.assertEqual(events,['released_l1424','released_l1428']);events.clear()
   with patch.object(submit,'admit',side_effect=lambda j,p:dict(status='FAILED') if j.variant=='l1424' else admitted(j,p)):
    with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all']),1)
   self.assertEqual(events,['released_l1428','vc','vc','vc'])
  for target in ('all',*config.MODELS,*config.TASKS):
   with contextlib.redirect_stdout(io.StringIO()) as s:self.assertEqual(submit.main([target,'--check-args']),0)
   v=json.loads(s.getvalue());self.assertEqual(v['total_gpu_jobs'],6 if target=='all' else 3 if target in config.MODELS else 1)
   for c in v['commands'].values():self.assertEqual(c[c.index('-g')+1],'1');self.assertEqual(c[c.index('-p')+1],'pdgpu-3090')
  for job in submit.jobs(config.parser(True).parse_args(['all','--check-args'])):
   other=config.resolve(config.parser().parse_args(config.forwarded(job)));self.assertEqual(other.checkpoint,job.checkpoint);self.assertEqual(other.model,config.MODELS[job.variant]['key'])
 def test_exact_loader_dispatch_and_reuse_binding(self):
  for variant in config.MODELS:
   a=config.resolve(config.parser().parse_args(['--task',variant+'_correct']));runtime=importlib.import_module(config.MODELS[variant]['runtime']);obj=object()
   with patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch('samsone_stage1.environment.check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(data,'catalog',return_value=([],{})),patch.object(data,'prepare_plan',return_value=[]),patch.object(runtime,'construct',return_value=(obj,dict(checkpoint_sha256='ckpt'))) as call,patch.object(preflight,'asset_identity',return_value='assets'),patch.object(reuse,'Prior',return_value=EmptyPrior()):
    loaded,*_=preflight.admission(a);self.assertIs(loaded,obj);call.assert_called_once_with(a,device='cpu',dtype='float32')

class Pipeline(unittest.TestCase):
 def test_real_worker_six_tasks_interruption_resume_complete_reuse_pack(self):
  import numpy as np,soundfile as sf
  from samsone356m_mesh_second_loop.frontend import inspect_audio
  with tempfile.TemporaryDirectory() as temp,patch.object(config,'ROWS',3):
   root=Path(temp);ar=root/'audio';ar.mkdir();rows=[];plan=[]
   for i in range(3):
    sf.write(ar/(str(i)+'.wav'),np.sin(np.arange(8000+i*23)/31),16000,subtype='PCM_16')
    r=dict(row_index=i,id=str(i),question='Which sound?',choices=['one','two',''][:2+i%2],gold_slot=1,answer='two',audio_relative=str(i)+'.wav',official_record={});r['prompt']=next(data.rotations(r))[2]['prompt'];rows.append(r)
    plan.append(dict(inspect_audio(ar/(str(i)+'.wav')),audio_relative=str(i)+'.wav',source_fold=0,source_group=str(i),row_index=i,donor_row=(i+1)%3,duration_relative_error=0))
   metadata=root/'meta.json';metadata.write_text(json.dumps(rows),encoding='utf-8')
   def admit(a,device='cpu'):
    torch.manual_seed(771);obj,_=tiny(a.variant,public=True);ds=[data.describe(obj,r) for r in rows]
    bindings=dict(checkpoint='fixture_'+a.variant,catalog=config.sha(rows),prompts=config.sha(ds),rotations='same_rotations',audio_plan=config.sha(plan),source=config.source_identity(),assets='fixture',reuse=config.sha(EmptyPrior.identity))
    return obj,rows,ds,plan,EmptyPrior(),dict(bindings=bindings,dataset_audit=dict(metadata_sha256=config.file_sha(metadata)),reuse=EmptyPrior.identity,fixture=True)
   for task in config.TASKS:
    a=config.resolve(config.parser().parse_args(['--task',task,'--metadata-json',str(metadata),'--audio-root',str(ar),'--dataset-dir',str(ar),'--output-root',str(root/'out'),'--prior24-root',str(root/'prior24'),'--prior28-root',str(root/'prior28')]))
    actual=engine.Engine.collect
    def interrupted(e,*args,**kw):
     if args[2]['row_index']==1:raise RuntimeError('intentional interruption')
     return actual(e,*args,**kw)
    with patch.object(preflight,'admission',side_effect=admit),patch.object(engine.Engine,'collect',new=interrupted),contextlib.redirect_stdout(io.StringIO()):
     with self.assertRaisesRegex(RuntimeError,'intentional'):worker.run(a,dict(name='CPU fixture'),'cpu')
    self.assertEqual(len(storage.Journal(a.output_dir,rows,task).rows),1)
    with (a.output_dir/'questions.jsonl').open('ab') as stream:stream.write(b'{partial')
    with patch.object(preflight,'admission',side_effect=admit),contextlib.redirect_stdout(io.StringIO()):worker.run(a,dict(name='CPU fixture'),'cpu')
    self.assertTrue(list(a.output_dir.glob('*.partial-*.bin')))
    cfg,_,_,_,qq,report=storage.complete(a.output_dir,task);self.assertEqual(report['rows_completed'],3)
    before=(a.output_dir/'questions.jsonl').read_bytes()
    with patch.object(preflight,'admission',side_effect=admit),patch.object(engine.Engine,'collect',side_effect=AssertionError('completed must not infer')),contextlib.redirect_stdout(io.StringIO()):worker.run(a,dict(name='CPU fixture'),'cpu')
    self.assertEqual(before,(a.output_dir/'questions.jsonl').read_bytes())
    broken=copy.deepcopy(qq[0]);next(iter(broken['decisions'].values()))['content_aligned_probabilities'][0]=999;broken['record_sha256']=config.sha({k:v for k,v in broken.items() if k!='record_sha256'})
    with self.assertRaises(ValueError):storage.validate(broken,rows[0],task)
   with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(pack.main(['all','--output-root',str(root/'out')]),0)
   import tarfile
   with tarfile.open(root/'out'/(config.NAME+'_all_results.tar.gz')) as tar:
    names=tar.getnames();self.assertEqual(len(names),49);self.assertIn('transfer_manifest.json',names);self.assertFalse(any('cache' in n or 'traces' in n for n in names))
