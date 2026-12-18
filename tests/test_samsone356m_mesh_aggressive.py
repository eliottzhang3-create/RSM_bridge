"""Real native32 MeSH math, labels, gradients, full data and DDP recovery."""
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from samsone_stage1 import common
common.offline();common.vendor()
from samsone356m_mesh_l14_28x2_aggressive_init import contract,model,recurrent,data,optimization,checkpoint,preflight,train,staging,smoke
from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import fixture,LocalDDP,collective
from samsone_spri_nonloop_gradient_reference import batch
ROOT=Path(__file__).resolve().parents[1]

def tiny_bundle(text):
    native,instance,audit=parent_bundle(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    recurrent.install(native.text_model.model)
    return model.TrainingModel(native),instance,audit

def local_update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

class Tests(unittest.TestCase):
    def test_only_two_initial_bias_tensors_differ_from_original_and_training_sources_match(self):
        from test_samsone356m_mesh import tiny_bundle as original_bundle
        from samsone356m_mesh_l14_28x2 import contract as original
        old=original_bundle(self.text)[0];new=tiny_bundle(self.text)[0]
        a,b=old.state_dict(),new.state_dict()
        self.assertEqual(set(a),set(b))
        changed={n for n in a if not torch.equal(a[n],b[n])}
        self.assertEqual(changed,{
            'audio_lm.text_model.model.model.routers.read_0.bias',
            'audio_lm.text_model.model.model.routers.read_final.bias'})
        for name,router in new.audio_lm.text_model.model.model.routers.items():
            self.assertEqual(int(router.weight.count_nonzero()),0)
            self.assertTrue(torch.equal(router.bias,torch.tensor(contract.ROUTER_INIT_BIAS[name])))
        self.assertEqual({k for k in original.RECIPE if original.RECIPE[k]!=contract.RECIPE[k]},
                         {'route','router_bias_init'})
        for name in ('initialization.py','recurrent.py','model.py','data.py','native_text.py',
                     'native_preprocessing.py','train.py','optimization.py','checkpoint.py','preflight.py','smoke.py'):
            self.assertEqual((original.PACKAGE/name).read_bytes(),(contract.PACKAGE/name).read_bytes(),name)
        self.assertFalse(optimization.build_optimizer(new,contract.geometry(1477384)).state)

    def test_requested_softmax_and_actual_core_coda_additive_memory_coefficients(self):
        wrapped,_,_=tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
        # Independent double-precision probabilities from the requested literal biases.
        probs={name:torch.softmax(torch.tensor(bias,dtype=torch.float64),-1)
               for name,bias in contract.ROUTER_INIT_BIAS.items()}
        torch.testing.assert_close(probs['read_0'],torch.tensor([.06082986264102501,.7790544,.1496173,.0052492,.0052492],dtype=torch.float64),rtol=0,atol=6e-8)
        torch.testing.assert_close(probs['read_final'],torch.tensor([.003214132591791,.003214132591791,.7864723,.2038853,.003214132591791],dtype=torch.float64),rtol=0,atol=6e-8)
        for name,router in core.routers.items():
            actual=torch.softmax(router(torch.randn(2,7,16)),dim=-1)
            torch.testing.assert_close(actual,probs[name].float().expand_as(actual),rtol=0,atol=1e-7)
        core.audit_mode=True
        x=torch.randn(1,7,16)
        core(inputs_embeds=x,attention_mask=torch.ones(1,7,dtype=torch.long),use_cache=False)
        a=core.last_audit
        second=[.06082986264102501,.7600581575861204,.1512701517731526]
        coda=[.0032141325917910074,.009669804417206324,.7672327580286605,.2037578287197208]
        expected=sum(c*t for c,t in zip(second,[x,a['prelude_output'],a['core0_output']]))
        torch.testing.assert_close(a['core1_input'],expected,rtol=2e-6,atol=2e-6)
        expected=sum(c*t for c,t in zip(coda,[x,a['prelude_output'],a['core0_output'],a['core1_output']]))
        torch.testing.assert_close(a['coda_input'],expected,rtol=2e-6,atol=2e-6)
        self.assertEqual(core.last_layer_trace,contract.TRACE)
        core.audit_mode=False;core.last_audit={}

    def test_all_update_lrs_wd_permutations_and_full_v4_tokens_match_original(self):
        from samsone356m_mesh_l14_28x2 import contract as original,train as original_train,data as original_data
        from test_samsone356m_mesh import tiny_bundle as original_bundle
        g=contract.geometry(1477384)
        self.assertEqual(g,original.geometry(1477384))
        self.assertEqual(contract.PEAKS,original.PEAKS);self.assertEqual(contract.DECAYS,original.DECAYS)
        for completed in range(g['total_steps']):self.assertEqual(contract.lrs_at(completed,g),original.lrs_at(completed,g))
        for epoch in range(2):
            order=train.epoch_order(1477384,epoch)
            self.assertEqual(order,original_train.epoch_order(1477384,epoch))
            for update in (0,1,g['steps_per_epoch']-1):
                for rank in range(8):self.assertEqual(train.update_indices(order,update,rank,g),original_train.update_indices(order,update,rank,g))
        new=tiny_bundle(self.text)[0];old=original_bundle(self.text)[0]
        new_opt=optimization.build_optimizer(new,g)
        from samsone356m_mesh_l14_28x2.optimization import build_optimizer as original_optimizer
        self.assertEqual(checkpoint.inventory(new,new_opt),checkpoint.inventory(old,original_optimizer(old,g)))
        f=fixture(self.folder,9,full_answer='because the train is passing. '*180)
        with patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('metadata admission audio decode')):
            ia=data.build_index(f.filtered,self.text,self.folder/'new-cache')
            ib=original_data.build_index(f.filtered,self.text,self.folder/'old-cache')
        a,b=data.Records(ia),original_data.Records(ib)
        self.addCleanup(a.close);self.addCleanup(b.close)
        self.assertEqual(len(a),len(b))
        for i in range(len(a)):self.assertEqual(a[i],b[i])
        self.assertGreater(a.seal['max_sequence_tokens'],500)

    def test_learned_router_state_full_resume_is_not_reset_and_original_route_rejected(self):
        from samsone356m_mesh_l14_28x2 import contract as original,checkpoint as original_checkpoint,optimization as original_optimization
        from test_samsone356m_mesh import tiny_bundle as original_bundle
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,4)
        opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,30,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        value=copy.deepcopy(checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped)))
        core=wrapped.audio_lm.text_model.model.model
        for name in ('read_0','read_final'):
            self.assertTrue(bool(core.routers[name].weight.ne(0).any()))
            self.assertFalse(torch.equal(core.routers[name].bias,torch.tensor(contract.ROUTER_INIT_BIAS[name])))
        restored,_,_=tiny_bundle(self.text);new_opt=optimization.build_optimizer(restored,g)
        checkpoint.validate(value,restored,new_opt,c)
        restored.load_state_dict(value['state_dict'],strict=True);new_opt.load_state_dict(value['optimizer'])
        for n,p in wrapped.state_dict().items():self.assertTrue(torch.equal(p,restored.state_dict()[n]),n)
        for optid,state in opt.state_dict()['state'].items():
            for n,p in state.items():self.assertTrue(torch.equal(p,new_opt.state_dict()['state'][optid][n]))
        old=original_bundle(self.text)[0];oldopt=original_optimization.build_optimizer(old,g)
        with self.assertRaises(ValueError):original_checkpoint.validate(value,old,oldopt,{'recipe':original.RECIPE,'geometry':g})
        oldvalue=original_checkpoint.payload(old,oldopt,{'recipe':original.RECIPE,'geometry':g},1,
            [checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(old))
        with self.assertRaises(ValueError):checkpoint.validate(oldvalue,restored,new_opt,c)
        # Next actual update preserves learned values and loaded Adam moments.
        local_update(wrapped,[batch([10,40,50,0])],[True],opt)
        local_update(restored,[batch([10,40,50,0])],[True],new_opt)
        for n,p in wrapped.state_dict().items():torch.testing.assert_close(p,restored.state_dict()[n],rtol=0,atol=0,msg=n)

    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-mesh-aggressive-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)

    def test_install_preserves_all_values_parameter_objects_and_exact_router_initialization(self):
        native,instance,_=parent_bundle(self.text,wrap=False)
        before={n:p.detach().clone() for n,p in native.state_dict().items()}
        objects=dict(native.named_parameters());core=recurrent.install(native.text_model.model)
        for n,p in before.items():self.assertTrue(torch.equal(p,native.state_dict()[n]),n)
        for n,p in objects.items():self.assertIs(p,dict(native.named_parameters())[n])
        self.assertEqual(len({id(r) for r in core.routers.values()}),6)
        for name,r in core.routers.items():
            self.assertEqual(int(r.weight.count_nonzero()),0)
            self.assertTrue(torch.equal(r.bias,torch.tensor(contract.ROUTER_INIT_BIAS[name])))
        with self.assertRaises(ValueError):recurrent.install(native.text_model.model)

    def test_independent_five_slot_equations_queries_and_full_gradients(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        wrapped,_,_=tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
        core.audit_mode=True
        # Nonzero weights make input-vs-output query errors observable.
        with torch.no_grad():
            for router in core.routers.values():router.weight.normal_(0,.03)
        x=torch.randn(2,7,16,requires_grad=True);mask=torch.tensor([[1]*7,[1]*5+[0]*2])
        actual=core(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        a=core.last_audit
        self.assertTrue(torch.equal(a['initial_memory'][:,0],x.detach()*mask[:,:,None]))
        self.assertEqual(int(a['initial_memory'][:,1:].count_nonzero()),0)
        for i in range(2):
            for name in (f'write_{i}','read_0' if i==0 else 'read_final'):
                self.assertTrue(torch.equal(a[name+'_query'],a[f'core{i}_input']))
        positions=torch.arange(7);pos=positions[None,:]
        causal=create_causal_mask(config=core.config,input_embeds=x,attention_mask=mask,
            cache_position=positions,past_key_values=None,position_ids=pos)
        rope=core.rotary_emb(x,pos);valid=mask[:,:,None];h=x*valid
        slots=[h]+[torch.zeros_like(h) for _ in range(4)]
        def route(name,q):
            r=core.routers[name]
            return torch.softmax(torch.nn.functional.linear(q,r.weight,r.bias),-1)
        def write(value,w):
            return [s+value*w[:,:,i:i+1] for i,s in enumerate(slots)]
        def read(w):return sum(s*w[:,:,i:i+1] for i,s in enumerate(slots))*valid
        def blocks(h,ids):
            for i in ids:h=core.layers[i](h,attention_mask=causal,position_ids=pos,
                past_key_value=None,cache_position=positions,position_embeddings=rope)*valid
            return h
        h=blocks(h,range(13));slots=write(h,route('write_pre',h));h=read(route('read_pre',h))
        for i in range(2):
            entry=h;value=blocks(entry,range(13,28))
            slots=write(value,route(f'write_{i}',entry))
            h=read(route('read_0' if i==0 else 'read_final',entry))
        expected=core.norm(blocks(h,range(28,32)))*valid
        torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
        params=[x,*[p for p in core.parameters() if p.requires_grad]]
        ga=torch.autograd.grad(actual.square().mean(),params,retain_graph=True)
        ge=torch.autograd.grad(expected.square().mean(),params)
        for a,e in zip(ga,ge):torch.testing.assert_close(a,e,rtol=3e-4,atol=1e-6)
        self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
        core.audit_mode=False;core.last_audit={}

    def test_native_labels_causality_all32_and_router_gradients_frozen_roles(self):
        wrapped,_,_=tiny_bundle(self.text);b=batch([10,20,30,0])
        result=model.source_probe(wrapped,b)
        self.assertEqual(result['layer_trace'],list(contract.TRACE))
        wrapped(b).backward();report=model.gradient_audit(wrapped,detailed=True)
        self.assertTrue(all(v>0 for v in report['roles'].values()))
        self.assertTrue(all(p.grad is None for p in wrapped.parameters() if not p.requires_grad))
        core=wrapped.audio_lm.text_model.model.model
        with self.assertRaises(ValueError):core(inputs_embeds=torch.ones(1,2,16),attention_mask=torch.ones(1,2),use_cache=True)
        self.assertIs(wrapped.audio_lm.text_model.embedding_layer.weight,wrapped.audio_lm.text_model.model.lm_head.weight)

    def test_microbatch_mean_objective_and_three_curves_not_global_token_ce(self):
        wrapped,_,_=tiny_bundle(self.text);reference=copy.deepcopy(wrapped);g=contract.geometry(100,1,1,2)
        opt=optimization.build_optimizer(wrapped,g);refopt=optimization.build_optimizer(reference,g)
        items=[batch([10,20,0]),batch([10,30,40,50,60,0])]
        losses=[reference(b) for b in items];objective=sum(losses)/2
        objective.backward();torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.);refopt.step()
        loss,_,routes=local_update(wrapped,items,[True,True],opt)
        self.assertAlmostEqual(loss,float(objective.detach()),places=5)
        weighted=(float(losses[0].detach())*2+float(losses[1].detach())*5)/7
        self.assertGreater(abs(loss-weighted),1e-7)
        for n,p in wrapped.named_parameters():torch.testing.assert_close(p,dict(reference.named_parameters())[n],rtol=2e-5,atol=2e-7,msg=n)
        self.assertEqual(set(routes),set(contract.ROUTER_INIT_BIAS))
        for v in routes.values():self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)
        prod=contract.geometry(1477384)
        self.assertEqual((prod['total_steps'],prod['warmup_steps'],prod['last_update_rows']),(23086,1155,8))
        for role,peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0,prod,role),1e-6)
            self.assertEqual(contract.lr_at(1154,prod,role),peak)
            self.assertAlmostEqual(contract.lr_at(23085,prod,role),peak*.1,places=14)
        ids=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(opt.param_groups),5)

    def test_production960_meta_inventory_only28830_new_parameters(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        config=LlamaConfig.from_pretrained(contract.PACKAGE/'assets/smollm2-360m',local_files_only=True)
        config.vocab_size=34111
        with torch.device('meta'):
            lm=LlamaForCausalLM(config)
        original=sum(p.numel() for p in lm.model.parameters())
        mesh=recurrent.MeshDecoder(lm.model)
        self.assertEqual(sum(p.numel() for p in mesh.parameters())-original,28830)
        self.assertEqual(len(mesh.layers),32)
        self.assertTrue(all(tuple(r.weight.shape)==(5,960) for r in mesh.routers.values()))

    def test_v4_complete_cot_over500_no_audio_admission_and_real_wav_frontend(self):
        f=fixture(self.folder,9,full_answer='because the train is passing. '*180)
        with patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no admission decode')):
            index=data.build_index(f.filtered,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        self.assertGreater(records.seal['max_sequence_tokens'],500)
        wrapped,instance,_=tiny_bundle(self.text)
        item,features=data.AudioDataset(records,instance)[records.seal['longest_row']]
        self.assertEqual(item['post'][-1],0)
        b=data.collate([(item,features)],self.tokenizer)
        self.assertEqual(int(b['response_mask_batch'].sum()),sum(item['response']))
        self.assertTrue(torch.isfinite(wrapped(b)))

    def test_published_model_only_strict_restore_before_router_install_and_wrong_source_rejection(self):
        from samsone_stage1.runtime import load_checkpoint
        import samsone356m_mesh_l14_28x2_aggressive_init.initialization as init
        native,_,_=parent_bundle(self.text,wrap=False)
        path=self.folder/'published.ckpt'
        source={'audio_lm.'+n:p.bfloat16() if p.is_floating_point() else p for n,p in native.state_dict().items()}
        torch.save({'state_dict':source,'optimizer':{'must_not_restore':True}},path)
        def construct(args,**kw):
            raw,instance,audit=parent_bundle(self.text,wrap=False)
            load_checkpoint(raw,args.checkpoint)
            return instance,dict(checkpoint_sha256=contract.identity(path)['sha256'])
        args=SimpleNamespace(checkpoint=path)
        with patch.object(init,'construct',side_effect=construct),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
            wrapped,_,_=model.build(args,torch.device('cpu'))
        for name,value in source.items():self.assertTrue(torch.equal(value.float(),wrapped.state_dict()[name]),name)
        self.assertFalse(optimization.build_optimizer(wrapped,contract.geometry(100)).state)
        with patch.object(init,'construct',side_effect=construct):
            with self.assertRaisesRegex(ValueError,'SHA256'):model.build(args,torch.device('cpu'))

    def test_checkpoint_rejects_foreign_schema_bad_moments_and_named_lr(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,2);opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        value=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(value,wrapped,opt,c),1)
        for mutate in (lambda x:x.update(schema_version=451),
                       lambda x:x['scheduler']['next_lrs'].update(router=3.),
                       lambda x:x['optimizer']['state'].pop(next(iter(x['optimizer']['state'])))):
            bad=copy.deepcopy(value);mutate(bad)
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,c)

    def test_longest_probe_exact_model_rng_restore_and_fresh_formal_moments(self):
        wrapped,instance,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,4)
        class Dataset:
            records=SimpleNamespace(seal={'longest_row':0})
            def __getitem__(self,i):
                return {'pre':[],'post':[10,20,0],'response':[0,1,1]}, {'input_features':torch.ones(1,50,384)*.2}
        before={n:p.clone() for n,p in wrapped.state_dict().items()};rng=torch.get_rng_state().clone()
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
            result=smoke.node_smoke(LocalDDP(wrapped),Dataset(),self.tokenizer,g,torch.device('cpu'),collective)
        self.assertTrue(result['state_rng_restored']);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(p,wrapped.state_dict()[n]) for n,p in before.items()))
        self.assertFalse(optimization.build_optimizer(wrapped,g).state)

    def launch(self,config,stop=None,mode=None):
        path=self.folder/'config.json';path.write_text(json.dumps(config))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_mesh_aggressive_cpu_worker.py'),str(path)]
                if mode:command.append(mode)
                elif stop is not None:command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-16000:])
        finally:
            for p in processes:
                if p.poll() is None:p.kill()
                p.wait()
            for stream,_ in streams:stream.close()

    def test_real_two_rank_micro_mean_unequal_target_lengths_and_empty_rank(self):
        output=self.folder/'reference.json'
        self.launch({'text_model_dir':str(self.text),'reference_output':str(output)},mode='reference')
        self.assertEqual(json.loads(output.read_text())['status'],'PASS')

    def test_two_epoch_full_trainer_tail_and_mid_epoch_boundary_resume(self):
        f=fixture(self.folder,33);index=data.build_index(f.filtered,self.text,self.folder/'cache');seal=data.verify_index(index)
        g=contract.geometry(33,2,4,4)
        c=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],
            dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        config=dict(contract=c,index_dir=str(index),data_dir=str(f.filtered),text_model_dir=str(self.text),
            output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2)
        self.launch(config)
        final=torch.load(Path(config['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2):
            split=dict(config,output_root=str(self.folder/f'split{stop}'));self.launch(split,stop)
            saved=Path(split['output_root'])/f'formal/checkpoints/model--step-{stop}.ckpt'
            split.update(resume_checkpoint=str(saved),resume_step=stop,resume_identity=contract.identity(saved))
            self.launch(split)
            run=Path(split['output_root'])/'formal';report=json.loads((run/'training_report.json').read_text())
            self.assertTrue(report['complete_all_epochs_coverage']);self.assertEqual(report['total_training_rows'],66)
            actual=torch.load(run/'checkpoints/model--step-4.ckpt',weights_only=True)
            for n,p in final['state_dict'].items():torch.testing.assert_close(p,actual['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
            for k,s in final['optimizer']['state'].items():
                for n,p in s.items():torch.testing.assert_close(p,actual['optimizer']['state'][k][n],rtol=1e-5,atol=1e-8)

    def test_staging_missing_size_raw_bytes_owner_and_source_change(self):
        f=fixture(self.folder,9);index=data.build_index(f.filtered,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close);root=self.folder/'stage'
        with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch.object(staging,'remaining_memory',return_value=None):
            stager=staging.Stager(records,root,'owner',2);stager.thread.join();stager.close()
            self.assertIsNone(stager.error);self.assertTrue(stager.complete)
            for path in stager.entries:self.assertEqual(Path(path).read_bytes(),(root/staging.local_name(path)).read_bytes())
            with self.assertRaises(ValueError):staging.cleanup(root,'other')
            staging.cleanup(root,'owner')
            with patch.object(staging,'remaining_memory',return_value=0):
                with self.assertRaises(RuntimeError):staging.Stager(records,root,'small',2)
                staging.cleanup(root,'small')

    def test_launcher_cpu_failure_zero_submit_and_exactly_one_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((contract.ROOT/'run_samsone356m_mesh_l14_28x2_aggressive_init_3090.sh').read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for value in ('physical32 logical47 slots5 routers6 params28830','GBS128 micro4 GA4','microbatch_mean_CE','samsone_356m_model_bf16.ckpt'):
            self.assertIn(value,result.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { return 0; }\n',newline='\n')
        binaries=self.folder/'bin';binaries.mkdir()
        (binaries/'python').write_text('#!/usr/bin/env bash\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (binaries/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'vc.txt'
        env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'VC_CAPTURE':capture.as_posix()}
        def call(*args,fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                'test',binaries.as_posix(),wrapper.as_posix(),*args],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call('--preflight-only').returncode,0);self.assertFalse(capture.exists())
        self.assertEqual(call(fail='7').returncode,7);self.assertFalse(capture.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        args=capture.read_text().splitlines();self.assertEqual(args.count('submit'),1)
        for key,value in (('-g','8'),('-c','64'),('-m','256G'),('-n','1')):self.assertEqual(args[args.index(key)+1],value)

    def test_cpu_admission_binds_v4_context_counts_source_and_no_audio(self):
        f=fixture(self.folder,9)
        released=self.folder/'published.ckpt';released.write_bytes(b'explicit constructor interface fixture')
        args=SimpleNamespace(data_dir=f.filtered,checkpoint=released,text_model_dir=str(self.text),
            whisper_dir=str(common.WHISPER_CONFIG_DIR),output_root=self.folder/'outer',
            index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',
            resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        counts=json.loads((f.filtered/'dataset_report.json').read_text())['retained_view_counts']
        def constructor(*a,**kw):
            wrapped,instance,audit=tiny_bundle(self.text)
            return wrapped,instance,dict(audit,checkpoint_sha256=contract.identity(released)['sha256'])
        with patch.object(preflight,'EXPECTED_ROWS',9),patch.object(preflight,'EXPECTED_VIEWS',counts),\
             patch.object(model,'build',side_effect=constructor),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('CPU admission audio decode')):
            result=preflight.prepare(args)
        self.assertEqual(result['contract']['context_limit'],8192)
        self.assertEqual(result['contract']['geometry']['epochs'],2)
        self.assertEqual(result['contract']['initialization'],contract.identity(released))
        with patch.object(model,'build',side_effect=AssertionError('counts must fail before model')):
            with self.assertRaisesRegex(ValueError,'1477384'):preflight.prepare(args)

    def test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        binaries=self.folder/'bin';binaries.mkdir()
        activate=self.folder/'conda/etc/profile.d/conda.sh';activate.parent.mkdir(parents=True)
        activate.write_text('conda() { return 0; }\n',newline='\n')
        (binaries/'python').write_text('#!/usr/bin/env bash\nif [[ "$*" == *"print(load_sealed"* ]]; then printf "%s\\n" "$OUT_ROOT"; fi\nprintf "%s\\n" "$@" >> "$CAPTURE"\n',newline='\n')
        (binaries/'torchrun').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\nexit 7\n',newline='\n')
        (binaries/'flock').write_text('#!/usr/bin/env bash\nexit 0\n',newline='\n')
        for p in binaries.iterdir():p.chmod(0o755)
        capture=self.folder/'calls'
        env={**os.environ,'RSMOL_CONDA_BASE':activate.parents[2].as_posix(),
            'CAPTURE':capture.as_posix(),'OUT_ROOT':(self.folder/'outer with spaces').as_posix()}
        result=subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
            'test',binaries.as_posix(),(contract.PACKAGE/'run.sh').as_posix(),'config with spaces'],env=env,capture_output=True,text=True)
        self.assertEqual(result.returncode,7,result.stderr)
        calls=capture.read_text().splitlines()
        for value in ('--nproc_per_node=8','samsone356m_mesh_l14_28x2_aggressive_init.train','--cleanup','--token'):
            self.assertIn(value,calls)
