"""Offline real tiny Transformer/WAV tests. No production accuracy claims."""
import contextlib
import copy
import importlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch
import torch
from samsone356m_mesh_l1424_mechanisms import config,data,engine,frontend,preflight,storage,submit,worker,pack

def tiny(variant='mesh',backend='sdpa',public=False):
    if public:
        from test_samsone356m_adqa_eval import native_public
        obj=native_public('original')
    else:
        from test_samsone356m_eval import instance
        obj=instance(backend)
    lm=obj.model.text_model.model
    lm.config.use_cache=False;lm.generation_config.use_cache=False
    lm.config.max_position_embeddings=8192
    lm.set_attn_implementation(backend)
    if variant=='mesh':
        from samsone356m_mesh_l14_24x2_stage2_from_released.recurrent import install
        install(lm)
        with torch.no_grad():
            for router in lm.model.routers.values():
                router.weight.normal_(0,.2);router.bias.normal_(0,.2)
    obj.model.eval().requires_grad_(False)
    return obj,engine.Engine(obj,variant)

def inputs():
    regions=['sep1','audio','audio','sep2','question','options','options','answer','answer','format','answer']
    row=dict(row_index=0,id='tiny',choices=['one','two','three','four'],gold_slot=1)
    d=dict(candidate_ids=[3,4,5,6],fine_regions=regions)
    return torch.randn(1,len(regions),16),torch.ones(1,len(regions),dtype=torch.long),row,d

def assert_logits(test,left,right):
    torch.testing.assert_close(torch.tensor(left['candidate_logits']),torch.tensor(right['candidate_logits']),atol=2e-6,rtol=2e-5)

class Trajectories(unittest.TestCase):
    def test_native_full_independent_early_two_backends_and_models(self):
        for variant in ('mesh','baseline'):
            for backend in ('eager','sdpa'):
                obj,e=tiny(variant,backend);p,m,row,d=inputs()
                saved={n:v.clone() for n,v in obj.model.state_dict().items()}
                out,validation=e.simple(p,m,row,d,verify=True)
                with torch.inference_mode():
                    native=e.native_logits(p,m)
                    torch.testing.assert_close(torch.tensor(out['full' if variant=='mesh' else 'native']['candidate_logits']),native[d['candidate_ids']],atol=2e-6,rtol=2e-5)
                    if variant=='mesh':
                        # Independent list-based memory, real physical blocks, explicit router equations.
                        e.prepare(p,m);core=e.core
                        def blocks(x,seq):
                            for i in seq:x=core.layers[i](x,attention_mask=e.causal,position_ids=e.pos,past_key_value=None,cache_position=e.positions,position_embeddings=e.rope)
                            return x
                        slots=[p,*[torch.zeros_like(p) for _ in range(4)]]
                        x=blocks(p,range(13))
                        for t in range(2):
                            q=x;v=x if t==0 else blocks(q,range(13,24))
                            w=core.routers[('write_pre','write_0')[t]](q).softmax(-1)
                            r=core.routers[('read_pre','read_0')[t]](q).softmax(-1)
                            slots=[s+w[:,:,b:b+1]*v for b,s in enumerate(slots)]
                            x=sum(r[:,:,b:b+1]*s for b,s in enumerate(slots))
                        r=core.routers['read_final'](x).softmax(-1)
                        he=sum(r[:,:,b:b+1]*s for b,s in enumerate(slots))
                        z=e.lm.lm_head(core.norm(blocks(he,range(24,32)))[:,-1])[0]
                        torch.testing.assert_close(torch.tensor(out['early']['candidate_logits']),z[d['candidate_ids']],atol=2e-6,rtol=2e-5)
                        self.assertEqual(out['early']['trajectory']['effective_layers'],32)
                        self.assertEqual(out['full']['trajectory']['effective_layers'],43)
                self.assertEqual(validation['native_full']['policy'],'record_only_no_atol_rtol_gate')
                self.assertTrue(all(torch.equal(v,obj.model.state_dict()[n]) for n,v in saved.items()))
                self.assertTrue(all(not x._forward_hooks and not x._forward_pre_hooks for x in obj.model.modules()))

    def test_sep_inventory_positions_vectors_scaling_and_audio_causality(self):
        obj,e=tiny();p,m,row,d=inputs()
        silent=p.clone();silent[:,1:3]=0
        other=p.clone();other[:,1:3]=torch.randn_like(other[:,1:3])
        ss=e.snapshot(silent,m);os=e.snapshot(other,m)
        seen=[];original=e.coda
        def coda(h,*args,**kw):seen.append(h.clone());return original(h,*args,**kw)
        with patch.object(e,'coda',side_effect=coda):out,audit,arrays=e.panel('sep',p,m,row,d,ss,os,False)
        self.assertEqual(len(out),25)
        assert_logits(self,out['full'],out['self_sep2'])
        assert_logits(self,out['full'],out['cross_sep1'])
        self.assertEqual(arrays['positions'].tolist(),[0,3,9])
        self.assertEqual(arrays['region_codes'].tolist(),[0,1,2])
        for name in ('correct','silence','other'):
            torch.testing.assert_close(torch.from_numpy(arrays[name+'_full']-arrays[name+'_early']),torch.from_numpy(arrays[name+'_delta']))
        self.assertTrue(torch.equal(torch.from_numpy(arrays['correct_delta'][0]),torch.from_numpy(arrays['other_delta'][0])))
        # First two calls are anchors, followed by 8 disjoint region removals.
        he,hf=seen[1],seen[0]
        for i,r in enumerate(('audio','question','options','answer','sep','sep1','sep2','format')):
            selected=e.select(d,r)
            self.assertTrue(torch.equal(seen[i+2][:,selected],he[:,selected]))
            self.assertTrue(torch.equal(seen[i+2][:,~selected],hf[:,~selected]))
        for r in ('sep1','sep2'):
            for lam in config.LAMBDAS:
                v=audit['validation']['sep_interventions'][f'{r}_scale_{lam:g}']['increment_norm']
                self.assertTrue(all(x>=0 for x in v))
        # SEP2 is earlier than text: changing options cannot change it.
        p2=p.clone();p2[:,5:7]+=3
        next_state=e.snapshot(p2,m)
        torch.testing.assert_close(next_state['full'][:,3],hf[:,3],rtol=0,atol=0)

    def test_actual_attention_zero_and_scope_and_union_in_path(self):
        from transformers.models.llama import modeling_llama
        obj,e=tiny(backend='eager');p,m,row,d=inputs();events=[]
        original=modeling_llama.eager_attention_forward
        def observe(module,q,k,v,mask,*args,**kw):
            out=original(module,q,k,v,mask,*args,**kw)
            events.append((module.layer_idx,mask.clone() if mask is not None else None,out[1].clone()))
            return out
        with patch.object(modeling_llama,'eager_attention_forward',side_effect=observe):
            out,audit,_=e.panel('path',p,m,row,d,verify=False)
        masked=[];union=[]
        for layer,mask,prob in events:
            if mask is None:continue
            oa=bool(torch.isneginf(mask[0,0,5,1]))
            ao=bool(torch.isneginf(mask[0,0,8,5]))
            if oa:
                masked.append(layer);self.assertIn(layer,range(13,24))
                self.assertTrue((prob[0,:,5:7,1:3]==0).all())
            if oa and ao:
                union.append(layer);self.assertIn(layer,range(18,24))
                self.assertTrue((prob[0,:,8,5:7]==0).all())
            torch.testing.assert_close(prob.sum(-1),torch.ones_like(prob.sum(-1)))
        self.assertEqual(masked[:11],list(range(13,24)));self.assertEqual(len(union),18)
        self.assertEqual(set(out),set(config.inventory('path',row)))
        assert_logits(self,out['full'],out['restore_end_all'])
        assert_logits(self,out['damaged'],out['self_end'])
        self.assertTrue(audit['validation']['late_AO']['OA_remains_blocked_in_damaged_branches'])

    def test_restore_core_before_write_mid_resume_and_normmatch(self):
        _,e=tiny();p,m,row,d=inputs();calls=[];original=e.run_blocks
        def observe(h,indices,*args,**kw):
            calls.append(list(indices));return original(h,indices,*args,**kw)
        with patch.object(e,'run_blocks',side_effect=observe):out,audit,_=e.panel('path',p,m,row,d)
        self.assertEqual(sum(c==list(range(18,24)) for c in calls),6)
        self.assertEqual(out['restore_mid_options']['trajectory']['patch_after_layer'],18)
        a=torch.randn(1,11,16);b=torch.randn_like(a);selected=e.select(d,'options')
        patched=e.patch(a,b,selected,True)
        torch.testing.assert_close(patched[:,selected].norm(dim=-1),a[:,selected].norm(dim=-1))
        self.assertTrue(torch.equal(patched[:,~selected],a[:,~selected]))
        self.assertEqual(out['restore_end_options']['trajectory']['patch'],'Core_output_before_write')

    def test_coda_real_suffix_single_norm_controls_and_block_scope(self):
        _,e=tiny();p,m,row,d=inputs();masked=[];original=e.blocks
        def observe(h,indices):
            for i in indices:
                if e.causal is not None and e.causal.ndim==4 and bool(torch.isneginf(e.causal[0,0,8,5])):
                    masked.append(i)
            return original(h,indices)
        with patch.object(e,'blocks',side_effect=observe):out,audit,_=e.panel('coda',p,m,row,d,verify=True)
        self.assertEqual(masked,[*range(24,28),*range(24,28),*range(28,32),*range(28,32)])
        self.assertEqual(len(out),39)
        assert_logits(self,out['full'],out['all_coda_L28'])
        assert_logits(self,out['damaged'],out['self_coda'])
        for base in ('early','damaged'):
            assert_logits(self,out['full'],out[base+'_readout_L32'])
            for layer in range(24,33):
                t=out[f'{base}_readout_L{layer}']['trajectory']
                self.assertEqual(t['branch_layers'],list(range(layer,32)))
                self.assertEqual(t['final_norm_calls'],1)
        self.assertEqual(sorted(audit['validation']['layer_geometry']['early'],key=int),[str(i) for i in range(24,33)])

    def test_masks_reject_future_empty_and_restore_after_error_diagnostic_not_gate(self):
        _,e=tiny();p,m,row,d=inputs();e.prepare(p,m)
        with self.assertRaises(ValueError):e.attention_mask(d,'audio',('answer',))
        causal=e.causal
        with e.observed(),patch.object(e,'blocks',side_effect=RuntimeError('deliberate')):
            with self.assertRaises(RuntimeError):e.run_blocks(p,[13],{13:torch.zeros(1)})
        self.assertIs(e.causal,causal)
        original=e.native_logits
        with patch.object(e,'native_logits',side_effect=lambda *a:original(*a)+10):
            _,v=e.simple(p,m,row,d,verify=True)
        self.assertGreater(v['native_full']['max_abs'],9)

class Inputs(unittest.TestCase):
    def test_shared_cache_concurrent_jobs_wait_and_produce_once(self):
        from concurrent.futures import ThreadPoolExecutor
        import time
        obj,_=tiny()
        with tempfile.TemporaryDirectory() as temp:
            front=frontend.Frontend(obj,Path(temp));calls=[]
            def produce():
                calls.append(1);time.sleep(.15)
                return dict(value=torch.ones(1,2)),dict(fixture=True)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(front.cached,'concurrency',dict(key='same'),produce) for _ in range(2)]
                results=[f.result(timeout=10) for f in futures]
            self.assertEqual(len(calls),1);self.assertEqual(sorted(r[2] for r in results),[False,True])

    def test_audio_plan_real_headers_roundtrip_and_tamper_rejected(self):
        import soundfile as sf
        import numpy as np
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);rows=[]
            for i in range(25):
                sf.write(root/(str(i)+'.wav'),np.sin(np.arange(200+i)/31+i),8000,subtype='PCM_16')
                rows.append(dict(id=str(i),audio_relative=str(i)+'.wav',official_record=dict(url='https://youtu.be/video'+str(i))))
            a=types.SimpleNamespace(audio_root=root);plan=data.audio_plan(a,rows)
            self.assertEqual(data.verify_plan(rows,plan),plan)
            self.assertEqual(plan,data.audio_plan(a,[dict(r,answer='arbitrary_GT') for r in rows]))
            bad=copy.deepcopy(plan);bad[0]['duration_relative_error']=999
            with self.assertRaises(ValueError):data.verify_plan(rows,bad)
            bad=copy.deepcopy(plan);bad[0]['donor_row']=0
            with self.assertRaises(ValueError):data.verify_plan(rows,bad)

    def test_real1000_all3653_BPE_regions_balanced_gold_blind(self):
        obj,_=tiny(public=True)
        a=types.SimpleNamespace(metadata_json=Path(r'C:\Xlance\assets\MMAR\MMAR-meta.json'),audio_root=Path('absent'))
        rows,_=data.catalog(a);views=0
        for row in rows:
            slots=[set() for _ in row['choices']]
            for shift,order,view in data.rotations(row):
                d=data.describe(obj,view);groups=d['fine_regions']
                self.assertEqual(groups[0],'sep1');self.assertEqual(groups[1:51],['audio']*50)
                self.assertEqual(groups[51],'sep2');self.assertEqual(groups[-1],'answer')
                self.assertEqual(len(groups),52+len(d['token_ids']))
                self.assertFalse(set(groups)-set(config.REGIONS))
                for j,origin in enumerate(order):slots[origin].add(j)
                if row['gold_slot'] is not None:self.assertEqual(order[view['gold_slot']],row['gold_slot'])
                blind=dict(view,gold_slot=None,answer='never included')
                self.assertEqual(data.describe(obj,blind),d);views+=1
            self.assertTrue(all(len(s)==len(row['choices']) for s in slots))
        self.assertEqual((len(rows),views),(1000,3653))
        self.assertEqual(sum(len(config.inventory('joint_mesh',r)) for r in rows),21918)
        self.assertEqual(sum(len(config.inventory('joint_baseline',r)) for r in rows),10959)

    def test_donor_bijection_hard_constraints_deterministic_and_impossible(self):
        meta=[dict(source_fold=i%5,source_group=str(i),encoded_sha256=str(i),valid_samples=16000+(i%31)*400) for i in range(1000)]
        donors=data.match_donors(meta);self.assertEqual(donors,data.match_donors(meta))
        self.assertEqual(len(set(donors)),1000)
        for i,j in enumerate(donors):
            self.assertNotEqual(i,j);self.assertEqual(meta[i]['source_fold'],meta[j]['source_fold'])
        with self.assertRaises(ValueError):data.match_donors([meta[0]])
        self.assertEqual(data.source_key(dict(official_record=dict(url='https://youtu.be/abc?t=2'),audio_relative='a')),data.source_key(dict(official_record=dict(url='https://youtube.com/watch?v=abc'),audio_relative='b')))

    def test_real_wav_frontend_native_silence_and_cross_model_cache(self):
        from samsone356m_mesh_mmar_analysis import frontend as native
        from samsone356m_mesh_second_loop.frontend import inspect_audio
        import numpy as np
        import soundfile as sf
        obj,_=tiny(public=True);row=dict(question='Which sound?',prompt='Which sound? a) one b) two',choices=['one','two'],gold_slot=0)
        d=data.describe(obj,row)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'audio.wav'
            sf.write(path,np.stack([np.sin(np.arange(12001)/33),np.cos(np.arange(12001)/35)],1),22050,subtype='PCM_16')
            front=frontend.Frontend(obj,root/'out');meta=inspect_audio(path)
            expected,mask,_=native.capture(obj,path,dict(d,_prompt=row['prompt']))
            proj,audit=front.audio(path,meta);prefix,newmask=front.prefix(proj,d)
            self.assertTrue(torch.equal(prefix,expected));self.assertTrue(torch.equal(mask,newmask))
            silent,sa=front.audio(path,meta,True);again,aa=front.audio(path,meta,True)
            self.assertTrue(torch.equal(silent,again));self.assertTrue(aa['encoder_cache_reused'])
            self.assertFalse(torch.equal(silent,proj))
            self.assertEqual(audit['processed_mask'],sa['processed_mask'])
            with torch.no_grad():next(obj.model.projector.parameters()).add_(.01)
            front2=frontend.Frontend(obj,root/'out')
            value,second=front2.audio(path,meta)
            self.assertTrue(second['encoder_cache_reused']);self.assertFalse(second['projector_cache_reused'])
            self.assertFalse(torch.equal(value,proj))
            folder=front.cache_root/'encoder'/audit['encoder_identity_sha256']
            (folder/'values.npz').write_bytes(b'bad')
            with self.assertRaises(ValueError):front.audio(path,meta)

class Entries(unittest.TestCase):
    def test_five_jobs_cpu_release_failure_isolation_and_previews(self):
        events=[]
        def admit(job,path):
            events.append('released_'+job.variant)
            return dict(status='READY_FOR_GPU',prepared_audio_plan=[],bindings={k:'shared' if k in ('catalog','prompts','rotations','audio_plan') else job.variant+k for k in config.BINDINGS})
        def vc(args,**kw):events.append('vc');return types.SimpleNamespace(returncode=0,stdout='mock_job',stderr='')
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'root',return_value=Path(temp)),patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch.object(submit,'admit',side_effect=admit),patch.object(subprocess,'run',side_effect=vc):
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all']),0)
            self.assertEqual(events,['released_mesh','released_baseline',*['vc']*5]);events.clear()
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all','--preflight-only']),0)
            self.assertEqual(events,['released_mesh','released_baseline']);events.clear()
            with patch.object(submit,'admit',side_effect=lambda j,p:dict(status='FAILED') if j.variant=='mesh' else admit(j,p)):
                with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(submit.main(['all']),1)
                self.assertEqual(events,['released_baseline','vc'])
        for target in ('all','mesh','baseline',*config.TASKS):
            with contextlib.redirect_stdout(io.StringIO()) as out:self.assertEqual(submit.main([target,'--check-args']),0)
            preview=json.loads(out.getvalue())
            for args in preview['commands'].values():
                self.assertEqual(args[args.index('-g')+1],'1');self.assertEqual(args[args.index('-p')+1],'pdgpu-3090')
        for j in submit.jobs(config.parser(True).parse_args(['all','--check-args'])):
            parsed=config.resolve(config.parser().parse_args(config.forwarded(j)))
            self.assertEqual(parsed.checkpoint,j.checkpoint);self.assertEqual(parsed.model,config.MODELS[j.variant]['key'])

    def test_exact_loader_dispatch_and_audio_plan_binding(self):
        for task in ('joint_mesh','joint_baseline'):
            a=config.resolve(config.parser().parse_args(['--task',task]));runtime=importlib.import_module(config.MODELS[a.variant]['runtime'])
            obj=object()
            with patch.object(config,'parents'),patch.object(config,'source_identity',return_value='source'),patch('samsone_stage1.environment.check',return_value=dict(status='ENVIRONMENT_READY')),patch.object(data,'catalog',return_value=([],{})),patch.object(data,'audio_plan',return_value=[]),patch.object(data,'verify_plan'),patch.object(runtime,'construct',return_value=(obj,dict(checkpoint_sha256='checkpoint'))) as call,patch.object(preflight,'asset_identity',return_value='assets'):
                # One metadata-only row avoids an empty duration average in this dispatch fixture.
                with patch.object(data,'audio_plan',return_value=[dict(source_fold=0,duration_relative_error=0)]):
                    loaded,*_=preflight.admission(a)
                self.assertIs(loaded,obj);call.assert_called_once_with(a,device='cpu',dtype='float32')

class Pipeline(unittest.TestCase):
    def test_real_worker_five_tasks_resume_reuse_compact_pack_and_corruption(self):
        from samsone356m_mesh_second_loop.frontend import inspect_audio
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp,patch.object(config,'ROWS',3):
            root=Path(temp);ar=root/'audio';ar.mkdir();rows=[];plan=[]
            for i in range(3):
                sf.write(ar/(str(i)+'.wav'),np.sin(np.arange(7000+i*23)/31),16000,subtype='PCM_16')
                r=dict(row_index=i,id=str(i),question='Which sound?',choices=['one','two',''][:2+i%2],gold_slot=1,answer='two',audio_relative=str(i)+'.wav',official_record={})
                r['prompt']=next(data.rotations(r))[2]['prompt'];rows.append(r)
                plan.append(dict(inspect_audio(ar/(str(i)+'.wav')),audio_relative=str(i)+'.wav',source_fold=0,source_group=str(i),row_index=i,donor_row=(i+1)%3,donor_id=str((i+1)%3),duration_relative_error=0))
            metadata=root/'meta.json';metadata.write_text(json.dumps(rows),encoding='utf-8')
            # Same tiny learned model is recreated deterministically at every admission.
            def admitted(a,device='cpu'):
                torch.manual_seed(351);obj,_=tiny(a.variant,public=True)
                ds=[data.describe(obj,r) for r in rows];rotation=[]
                for r in rows:
                    for shift,order,view in data.rotations(r):
                        if shift:rotation.append(dict(row_index=r['row_index'],shift=shift,order=order,description_sha256=config.sha(data.describe(obj,view))))
                bindings=dict(checkpoint='fixture_'+a.variant,catalog=config.sha(rows),prompts=config.sha(ds),rotations=config.sha(rotation),audio_plan=config.sha(plan),source=config.source_identity(),assets='fixture')
                return obj,rows,ds,plan,dict(bindings=bindings,dataset_audit=dict(metadata_sha256=config.file_sha(metadata)),fixture=True)
            for task in config.TASKS:
                a=config.resolve(config.parser().parse_args(['--task',task,'--metadata-json',str(metadata),'--audio-root',str(ar),'--dataset-dir',str(ar),'--output-root',str(root/'out')]))
                actual=engine.Engine.simple if task.startswith('joint_') else engine.Engine.panel
                method='simple' if task.startswith('joint_') else 'panel'
                def interrupted(e,*args,**kw):
                    r=args[2] if method=='simple' else args[3]
                    if r['row_index']==1:raise RuntimeError('intentional interruption')
                    return actual(e,*args,**kw)
                with patch.object(preflight,'admission',side_effect=admitted),patch.object(engine.Engine,method,new=interrupted),contextlib.redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(RuntimeError,'intentional'):worker.run(a,dict(name='CPU fixture'),'cpu')
                self.assertEqual(len(storage.Journal(a.output_dir,rows,task).rows),1)
                with patch.object(preflight,'admission',side_effect=admitted),contextlib.redirect_stdout(io.StringIO()):worker.run(a,dict(name='CPU fixture'),'cpu')
                cfg,_,_,_,qs,report=storage.complete(a.output_dir,task)
                self.assertEqual(report['rows_completed'],3)
                raw=(a.output_dir/'questions.jsonl').read_bytes()
                with patch.object(preflight,'admission',side_effect=admitted),patch.object(engine.Engine,method,side_effect=AssertionError('no reinference')),contextlib.redirect_stdout(io.StringIO()):worker.run(a,dict(name='CPU fixture'),'cpu')
                self.assertEqual(raw,(a.output_dir/'questions.jsonl').read_bytes())
                broken=copy.deepcopy(qs[0]);next(iter(broken['decisions'].values()))['content_aligned_probabilities'][0]=999
                broken['record_sha256']=config.sha({k:v for k,v in broken.items() if k!='record_sha256'})
                with self.assertRaises(ValueError):storage.validate(broken,rows[0],task,a.output_dir)
            with contextlib.redirect_stdout(io.StringIO()):self.assertEqual(pack.main(['all','--output-root',str(root/'out')]),0)
            import tarfile
            with tarfile.open(root/'out'/('samsone356m_mesh_l1424_mechanisms_all_results.tar.gz')) as tar:
                names=tar.getnames();self.assertIn('transfer_manifest.json',names)
                self.assertTrue(any('/sep_vectors/' in n for n in names))
                self.assertFalse(any('_frontend_cache' in n or 'prefix_cache' in n or '/traces/' in n for n in names))
            # Corrupted compact evidence must reject completed reuse/pack.
            folder=root/'out/sep'/config.MODELS['mesh']['run']/'step-4264'
            next((folder/'sep_vectors').glob('*.npz')).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):pack.audit(root/'out','sep')
