"""Real tiny32-layer tests; production weights, CUDA and vc are not available locally."""
import contextlib
import copy
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from transformers import LlamaConfig,LlamaForCausalLM
from samsone356m_mesh_second_loop import config,data,engine,frontend,storage,reuse,submit,pack,worker,preflight
from samsone356m_mesh_mmar_analysis import storage as old_storage,frontend as old_frontend

def tiny(variant='s1s2',backend='sdpa'):
    torch.manual_seed(351)
    c=LlamaConfig(hidden_size=16,intermediate_size=32,num_hidden_layers=32,num_attention_heads=4,
        num_key_value_heads=2,vocab_size=128,max_position_embeddings=8192,tie_word_embeddings=True,
        use_cache=False,attention_dropout=0.,bos_token_id=0,eos_token_id=0)
    c._attn_implementation=backend
    lm=LlamaForCausalLM(c).float().eval()
    package='samsone356m_mesh_l14_28x2_stage2'+('_from_released' if variant=='s2only' else '')
    importlib.import_module(package+'.recurrent').install(lm)
    with torch.no_grad():
        for router in lm.model.routers.values():router.weight.normal_(0,.2);router.bias.normal_(0,.2)
    lm.requires_grad_(False)
    obj=types.SimpleNamespace(model=types.SimpleNamespace(text_model=types.SimpleNamespace(model=lm),named_parameters=lm.named_parameters))
    return engine.Engine(obj),lm

def small_input():
    regions=['sep','audio','audio','sep','question','options','options','answer','answer']
    base=['sep','audio','audio','sep','question','option_label','option_body','answer_cue','answer_cue']
    return torch.randn(1,9,16),torch.ones(1,9,dtype=torch.long),dict(row_index=0,id='fixture',choices=['a','b','c','d'],gold_slot=2),dict(
        candidate_ids=[3,4,5,6],intervention_regions=regions,base_regions=base,regions=[*base[:-1],'readout'])

class Numerics(unittest.TestCase):
    def test_two_decoders_two_backends_native_and_independent_early_region_inputs(self):
        for variant in config.MODELS:
            for backend in ('eager','sdpa'):
                e,lm=tiny(variant,backend);p,m,row,d=small_input()
                before={n:t.clone() for n,t in lm.state_dict().items()}
                captured=[];original=e.coda
                def observe(h):captured.append(h.clone());return original(h)
                with patch.object(e,'coda',side_effect=observe): out,audit=e.collect(p,m,row,d,True,False)
                with torch.inference_mode():
                    native=e.native_logits(p,m)
                    e.prepare(p,m)
                    with e.observed():
                        _,trace=e.natural(p)
                        early=e.read(trace['snapshots'][1]['memory'],e.route('read_final',trace['snapshots'][1]['read']))
                        z=e.coda(early)
                torch.testing.assert_close(torch.tensor(out['full']['candidate_logits']),native[d['candidate_ids']],atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(torch.tensor(out['early']['candidate_logits']),z[d['candidate_ids']],atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(captured[1],early,atol=1e-5,rtol=1e-5)
                for j,r in enumerate(config.REGIONS):
                    sel=torch.tensor([v==r for v in d['intervention_regions']])
                    self.assertTrue(torch.equal(captured[2+j][:,sel],captured[1][:,sel]))
                    self.assertTrue(torch.equal(captured[2+j][:,~sel],captured[0][:,~sel]))
                self.assertEqual(set(out),set(config.CLEAN));self.assertEqual(audit['shared_boundary_blocks'],28)
                self.assertTrue(all(torch.equal(t,before[n]) for n,t in lm.state_dict().items()))
                self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in lm.modules()))

    def test_knockout_actual_probabilities_zero_only_second15layers_all_heads(self):
        from transformers.models.llama import modeling_llama
        e,lm=tiny(backend='eager');p,m,row,d=small_input();events=[]
        original=modeling_llama.eager_attention_forward
        def observed(module,query,key,value,attention_mask,*args,**kw):
            result=original(module,query,key,value,attention_mask,*args,**kw)
            events.append((attention_mask.detach().clone() if attention_mask is not None else None,result[1].detach().clone()))
            return result
        with patch.object(modeling_llama,'eager_attention_forward',side_effect=observed): e.collect(p,m,row,d,True,False)
        self.assertEqual(len(events),128)
        for start,(qr,kr) in zip((71,90,109),config.KNOCKOUTS.values()):
            query=[i for i,r in enumerate(d['intervention_regions']) if r==qr]
            keys=[i for i,r in enumerate(d['intervention_regions']) if r==kr]
            for mask,probs in events[start:start+15]:
                self.assertTrue(torch.isneginf(mask[0,0][query][:,keys]).all())
                self.assertTrue((probs[0,:,query][:,:,keys]==0).all())
                torch.testing.assert_close(probs.sum(-1),torch.ones_like(probs.sum(-1)))
            for _,probs in events[start+15:start+19]:self.assertTrue((probs[0,:,query][:,:,keys]>0).any())
        with e.observed(),torch.inference_mode():
            e.prepare(p,m);base=e.causal
            mask,_=e.knockout_mask(d['intervention_regions'],'answer','audio')
            with self.assertRaises(RuntimeError):
                with e.altered_attention(mask):raise RuntimeError('failure')
            self.assertIs(e.causal,base)

    def test_mask_causality_noop_endpoints_and_native_diagnostic_only(self):
        e,lm=tiny();p,m,row,d=small_input();e.prepare(p,m)
        with self.assertRaises(ValueError):e.knockout_mask(d['intervention_regions'],'audio','answer')
        actual=e.native_logits
        with patch.object(e,'native_logits',side_effect=lambda *args:actual(*args)+10):
            out,audit=e.collect(p,m,row,d,False,True)
        self.assertGreater(audit['validation']['native_full']['max_abs'],9)
        self.assertEqual(set(out),{'full','early'})
        self.assertEqual(audit['validation']['endpoint_zero']['max_abs'],0)
        self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in lm.modules()))

class Inputs(unittest.TestCase):
    def test_real1000_BPE_all_cyclic_orders_no_GT_leak_and_balanced_positions(self):
        from test_samsone356m_adqa_eval import native_public
        obj=native_public('original');obj.model.text_model.model.config.max_position_embeddings=8192
        a=types.SimpleNamespace(metadata_json=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'),audio_root=Path(r'C:\absent_audio'))
        rows,audit=data.catalog(a);count=0
        for row in rows:
            positions=[set() for _ in row['choices']]
            for shift,order,view in data.rotations(row):
                d=data.describe(obj,view);self.assertEqual(set(data.groups(d)),set(config.REGIONS))
                self.assertEqual(len(d['token_ids'])+52,len(d['intervention_regions']))
                for j,original in enumerate(order):positions[original].add(j)
                if row['gold_slot'] is not None:self.assertEqual(order[view['gold_slot']],row['gold_slot'])
                blind=dict(view,gold_slot=None,answer='a different unused GT')
                self.assertEqual(data.describe(obj,blind),d)
                count+=1
            self.assertTrue(all(len(p)==len(row['choices']) for p in positions))
        self.assertEqual(len(rows),1000);self.assertEqual(count,3653)
        self.assertEqual(sum(len(data.inventory(r)) for r in rows),17306)

    def test_real_wav_frontend_native_prefix_parity_and_silence_mask(self):
        from test_samsone356m_adqa_eval import native_public
        from samsone356m_mesh_l14_28x2_stage2.recurrent import install
        import numpy as np
        import soundfile as sf
        obj=native_public('original');lm=obj.model.text_model.model;lm.config.use_cache=False;lm.config.max_position_embeddings=8192;install(lm)
        row=dict(question='Which sound?',choices=['one','two'],prompt='Which sound? a) one b) two',gold_slot=0)
        d=data.describe(obj,row)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'real.wav';sf.write(path,np.stack([np.sin(np.arange(12001)/33),np.cos(np.arange(12001)/35)],1),22050,subtype='PCM_16')
            native,mask,audit=old_frontend.capture(obj,path,dict(d,_prompt=row['prompt']))
            front=frontend.Frontend(obj);meta=frontend.inspect_audio(path)
            projected,record=front.correct(path,meta);prefix,newmask=front.prefix(projected,d)
            self.assertTrue(torch.equal(native,prefix));self.assertTrue(torch.equal(mask,newmask))
            expected={k:v for k,v in record['features'].items() if 'mask' in k}
            silence,s=front.silence(meta['valid_samples'],expected)
            again,s2=front.silence(meta['valid_samples'],expected)
            self.assertTrue(torch.equal(silence,again));self.assertTrue(s2['encoder_cache_reused'])
            self.assertEqual(s['valid_samples'],meta['valid_samples']);self.assertFalse(s['encoder_cache_reused'])
            self.assertFalse(torch.equal(projected,silence))
            with self.assertRaises(ValueError):front.silence(meta['valid_samples'],{'bad':'mask'})

class Entries(unittest.TestCase):
    def test_preview_roundtrip_resources_and_CPU_release_before_one_vc(self):
        a=config.parser(True).parse_args(['all','--check-args']);jobs=submit.jobs(a)
        self.assertEqual([j.variant for j in jobs],list(config.MODELS))
        for j in jobs:
            other=config.resolve(config.parser().parse_args(config.forwarded(j)))
            self.assertEqual(other.checkpoint,j.checkpoint);self.assertEqual(other.model,'mesh')
        args=submit.command('all',Path('/admission.json'),'fixed')
        self.assertEqual(args[args.index('-g')+1],'1');self.assertEqual(args[args.index('-p')+1],'pdgpu-3090')
        events=[]
        def admitted(job,path):
            events.append('released_'+job.variant)
            return dict(status='READY_FOR_GPU',bindings={k:'shared' if k in ('catalog','prompts','rotations') else job.variant+k for k in config.BINDINGS})
        def vc(*args,**kw):events.append('vc');return types.SimpleNamespace(returncode=0,stdout='jobid',stderr='')
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'root',return_value=Path(temp)),patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch.object(submit,'admit',side_effect=admitted),patch.object(subprocess,'run',side_effect=vc):
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all']),0)
            self.assertEqual(events,['released_s1s2','released_s2only','vc'])
            events.clear()
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all','--preflight-only']),0)
            self.assertNotIn('vc',events)
        with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all','--check-args']),0)

    def test_wrong_loader_dispatch_is_not_a_checkpoint_path_swap(self):
        for variant in config.MODELS:
            a=config.resolve(config.parser().parse_args(['--variant',variant,'--no-prefix-reuse']))
            runtime=importlib.import_module(config.MODELS[variant]['runtime'])
            obj=object();rows=[]
            with patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch('samsone_stage1.environment.check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(data,'catalog',return_value=(rows,{})),patch.object(runtime,'construct',return_value=(obj,dict(checkpoint_sha256='checkpoint')) ) as construct,patch.object(preflight,'asset_identity',return_value='assets'):
                loaded,*_=preflight.admission(a)
            self.assertIs(loaded,obj);construct.assert_called_once_with(a,device='cpu',dtype='float32')

class Durable(unittest.TestCase):
    def test_prior_payload_identity_missing_and_corruption_no_cross_model_reuse(self):
        e,_=tiny();prefix,mask,row,d=small_input()
        raw=reuse.raw_description(d);metadata=dict(encoded_sha256='encoded',encoded_bytes=123)
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'ROWS',1),patch.object(reuse.old_config,'source_identity',return_value='original_fixture'):
            root=Path(temp);artifact=old_storage.save_arrays(root,'prefix_cache/row_00000.npz',dict(prefix=prefix.numpy(),mask=mask.numpy()))
            natural=dict(row_index=0,id=row['id'],sample_sha256=config.sha(row),prompt_sha256=config.sha(raw),
                decisions=dict(full={'fixture':1},early={'fixture':2}),prefix_cache=artifact,
                audio=dict(metadata,prefix_sha256=old_frontend.tensor_sha(prefix),mask_sha256=old_frontend.tensor_sha(mask)))
            natural['record_sha256']=config.sha(natural)
            for name in ('observations.jsonl','questions.jsonl'):(root/name).write_text(json.dumps(natural)+'\n',encoding='utf-8')
            bindings=dict(checkpoint='checkpoint',catalog=config.sha([row]),assets='assets')
            cfg=dict(model='mesh',checkpoint_spec=dict(schema=454,run=config.MODELS['s1s2']['run']),
                checkpoint_sha256='checkpoint',catalog_sha256=bindings['catalog'],assets_sha256='assets',
                prompts_sha256=config.sha([raw]),execution=dict(device_type='cpu'),source_sha256='original_fixture')
            cfg['protocol']=reuse.old_config.protocol()
            (root/'run_config.json').write_text(json.dumps(cfg),encoding='utf-8')
            report=dict(status='PASS',rows_completed=1,identity_sha256=config.sha(cfg),model_state_unchanged=True,
                questions_sha256=config.file_sha(root/'questions.jsonl'))
            (root/'analysis_report.json').write_text(json.dumps(report),encoding='utf-8')
            a=types.SimpleNamespace(prior_root=root,no_prefix_reuse=False,variant='s1s2')
            prior=reuse.Prior(a,[row],[d],bindings);p,m,audit=prior.load(0,metadata)
            self.assertTrue(torch.equal(p,prefix));self.assertTrue(audit['prefix_reused'])
            with self.assertRaises(ValueError):prior.load(0,dict(metadata,encoded_sha256='changed'))
            file=root/artifact['path'];file.rename(file.with_suffix('.missing'))
            self.assertIsNone(prior.load(0,metadata))
            file.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):prior.load(0,metadata)
            a.variant='s2only';self.assertEqual(reuse.Prior(a,[row],[d],bindings).records,[])
            a.variant='s1s2'
            with self.assertRaises(ValueError):reuse.Prior(a,[row],[d],dict(bindings,checkpoint='other'))

    def test_real_decisions_journal_partial_resume_corruption_and_content_mapping(self):
        e,_=tiny();p,m,row,d=small_input();clean,audit=e.collect(p,m,row,d,True,True)
        row.update(question='q',answer='c')
        decisions={}
        for name in data.inventory(row):
            shift=int(name.split('/')[0].split('_')[1]) if name.startswith('rotation_') else 0
            order=list(range(shift,4))+list(range(shift));view=dict(row,gold_slot=order.index(2))
            condition=name.split('/')[1]
            if shift:
                values=copy.deepcopy(clean[condition]);z=torch.tensor([0.,1.,2.,3.,4.,5.,6.,7.])
                from samsone356m_mesh_mmar_analysis.metrics import decision
                values=dict(decision(z,view,[3,4,5,6]),trajectory=values['trajectory'])
            else:values=copy.deepcopy(clean[condition])
            decisions[name]=storage.decorate(values,order)
        item=dict(row_index=0,id=row['id'],sample_sha256=config.sha(row),decisions=decisions,
            views={k:{} for k in ['clean','silence','rotation_01','rotation_02','rotation_03']})
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);j=storage.Journal(folder,[row]);j.append(item)
            with j.path.open('ab') as f:f.write(b'{incomplete')
            restored=storage.Journal(folder,[row]);self.assertEqual(len(restored.rows),1)
            self.assertTrue(list(folder.glob('*.partial-*.bin')))
            broken=restored.rows[0];broken['decisions']['clean/full']['predicted_original_slot']=99
            broken['record_sha256']=config.sha({k:v for k,v in broken.items() if k!='record_sha256'})
            j.path.write_text(json.dumps(broken)+'\n',encoding='utf-8')
            with self.assertRaises(ValueError):storage.Journal(folder,[row])

class Pipeline(unittest.TestCase):
    def test_actual_worker_three_questions_resume_completed_reuse_and_stdlib_pack(self):
        from test_samsone356m_adqa_eval import native_public
        from samsone356m_mesh_l14_28x2_stage2.recurrent import install
        import soundfile as sf
        import numpy as np
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'ROWS',3):
            root=Path(temp);audio_root=root/'audio';audio_root.mkdir()
            rows=[]
            for i in range(3):
                sf.write(audio_root/(str(i)+'.wav'),np.sin(np.arange(16000+i*333)/31),16000,subtype='PCM_16')
                choices=['one','two','','four'][:i+2]
                row=dict(row_index=i,id=str(i),question='Which sound?',answer='two',choices=choices,
                    gold_slot=1,gold_status='unique',audio_relative=str(i)+'.wav',fold=i,official_record=dict(category='fixture'))
                row['prompt']=next(data.rotations(row))[2]['prompt'];rows.append(row)
            metadata=root/'metadata.json';metadata.write_text(json.dumps(rows),encoding='utf-8')
            a=config.resolve(config.parser().parse_args(['--variant','s1s2','--metadata-json',str(metadata),
                '--audio-root',str(audio_root),'--dataset-dir',str(audio_root),'--output-root',str(root/'output'),
                '--prior-root',str(root/'no_prior')]))
            def admitted(*args,**kw):
                obj=native_public('original');lm=obj.model.text_model.model
                lm.config.use_cache=False;lm.generation_config.use_cache=False;lm.config.max_position_embeddings=8192;install(lm)
                ds=[data.describe(obj,r) for r in rows]
                bindings=dict(checkpoint='fixture_checkpoint',catalog=config.sha(rows),prompts=config.sha(ds),
                    source=config.source_identity(),assets='fixture_assets')
                prior=reuse.Prior(a,rows,ds,bindings);bindings['reuse']=config.sha(prior.identity)
                report=dict(bindings=bindings,dataset_audit=dict(metadata_sha256=config.file_sha(metadata)),
                    decision_count=sum(len(data.inventory(r)) for r in rows),fixture='CPU_tiny_constructor_not_production')
                return obj,rows,ds,prior,report
            actual=engine.Engine.collect
            def interrupted(e,p,m,row,d,*args,**kw):
                if row['row_index']==1:raise RuntimeError('intentional midrun interruption')
                return actual(e,p,m,row,d,*args,**kw)
            with patch.object(preflight,'admission',side_effect=admitted),patch.object(engine.Engine,'collect',new=interrupted),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(RuntimeError):worker.run_model(a,dict(name='CPU fixture'),'cpu')
            self.assertEqual(len(storage.Journal(a.output_dir,rows).rows),1)
            with patch.object(preflight,'admission',side_effect=admitted),contextlib.redirect_stdout(io.StringIO()):worker.run_model(a,dict(name='CPU fixture'),'cpu')
            cfg,_,_,questions,report=storage.complete(a.output_dir,'s1s2')
            self.assertEqual(report['rows_completed'],3)
            original=(a.output_dir/'questions.jsonl').read_bytes()
            with patch.object(preflight,'admission',side_effect=admitted),patch.object(engine.Engine,'collect',side_effect=AssertionError('completed must not infer')),contextlib.redirect_stdout(io.StringIO()):worker.run_model(a,dict(name='CPU fixture'),'cpu')
            self.assertEqual(original,(a.output_dir/'questions.jsonl').read_bytes())
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(pack.main(['s1s2','--output-root',str(a.output_root)]),0)
            import tarfile
            archive=a.output_root/'samsone356m_mesh_second_loop_s1s2_results.tar.gz'
            with tarfile.open(archive) as tar:
                names=tar.getnames();self.assertFalse(any('prefix_cache' in n or 'traces' in n for n in names))
                self.assertIn('transfer_manifest.json',names)
            bad=dict(questions[0]);bad['decisions']=dict(bad['decisions']);bad['decisions'].pop('clean/full')
            bad['record_sha256']=config.sha({k:v for k,v in bad.items() if k!='record_sha256'})
            with self.assertRaises(ValueError):storage.validate_record(bad,rows[0])
