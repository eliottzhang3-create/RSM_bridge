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
from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import contract,model,recurrent,data,optimization,checkpoint,preflight,train,staging,smoke
from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture

from samsone356m_mesh_adqa1000_fixture import fixture, small_contract
from samsone_spri_nonloop_gradient_reference import batch
ROOT=Path(__file__).resolve().parents[1]

def published_fixture(text,path):
    native,_,_=parent_bundle(text,wrap=False)
    state={'audio_lm.'+n:p.bfloat16() if p.is_floating_point() else p for n,p in native.state_dict().items()}
    torch.save({'state_dict':state,'optimizer':{'explicit_unrestored_fixture':True}},path)
    return state

def fixture_constructor(args,**kw):
    from samsone_stage1.runtime import load_checkpoint
    native,instance,audit=parent_bundle(args.text_model_dir,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    load_checkpoint(native,args.checkpoint)
    return instance,dict(audit,checkpoint_sha256=contract.identity(args.checkpoint)['sha256'])

def build_fixture_bundle(text,path):
    from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import initialization
    args=SimpleNamespace(checkpoint=Path(path),text_model_dir=str(text))
    with patch.object(initialization,'construct',side_effect=fixture_constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
        return model.build(args,torch.device('cpu'))

def tiny_bundle(text):
    native,instance,audit=parent_bundle(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    recurrent.install(native.text_model.model)
    return model.TrainingModel(native),instance,audit

def local_update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

class Tests(unittest.TestCase):
    def test_published_bf16_complete_load_fresh_routers_and_empty_optimizer(self):
        from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import initialization
        path=self.folder/'released.ckpt';state=published_fixture(self.text,path)
        args=SimpleNamespace(checkpoint=path,text_model_dir=str(self.text))
        def construct(*a,**kw):
            instance,audit=fixture_constructor(*a,**kw)
            self.original_parameters=dict(instance.model.named_parameters())
            return instance,audit
        with patch.object(initialization,'construct',side_effect=construct),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch('torch.optim.AdamW',side_effect=AssertionError('no source optimizer')):
            wrapped,_,audit=model.build(args,torch.device('cpu'))
        for n,v in state.items():self.assertTrue(torch.equal(v.float(),wrapped.state_dict()[n]),n)
        for n,p in self.original_parameters.items():self.assertIs(p,dict(wrapped.audio_lm.named_parameters())[n])
        for n,r in wrapped.audio_lm.text_model.model.model.routers.items():
            self.assertEqual(int(r.weight.count_nonzero()),0)
            self.assertTrue(torch.equal(r.bias,torch.tensor(contract.ROUTER_INIT_BIAS[n])))
        self.assertTrue(audit['fresh_original_routers_initialized']);self.assertFalse(audit['stage1_checkpoint_loaded'])
        self.assertFalse(audit['optimizer_created']);self.assertFalse(audit['rng_loaded'])
        opt=optimization.build_optimizer(wrapped,contract.geometry(272824))
        self.assertFalse(opt.state);self.assertTrue(all(g['lr']==1e-6 for g in opt.param_groups))


    def test_published_hash_race_and_actual_strict_tensor_rejection(self):
        from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import initialization
        path=self.folder/'released.ckpt';published_fixture(self.text,path)
        args=SimpleNamespace(checkpoint=path,text_model_dir=str(self.text))
        with patch.object(initialization,'construct') as ctor:
            with self.assertRaisesRegex(ValueError,'SHA256'):model.build(args,torch.device('cpu'))
            ctor.assert_not_called()
        sha=contract.identity(path)['sha256']
        def changed(*a,**kw):
            value=fixture_constructor(*a,**kw)
            with path.open('ab') as f:f.write(b'changed')
            return value
        with patch.object(initialization,'construct',side_effect=changed),patch.object(contract,'PUBLISHED_SHA256',sha):
            with self.assertRaisesRegex(ValueError,'changed'):model.build(args,torch.device('cpu'))
        published_fixture(self.text,path);good=torch.load(path,weights_only=True)
        key=next(n for n in good['state_dict'] if '.layers.0.self_attn.q_proj.weight' in n)
        for mutate in (lambda v:v['state_dict'].pop(key),
                       lambda v:v['state_dict'].__setitem__(key,v['state_dict'][key][:1]),
                       lambda v:v['state_dict'].__setitem__(key,v['state_dict'][key].double()),
                       lambda v:v['state_dict'][key].fill_(float('nan')),
                       lambda v:v['state_dict'].__setitem__('audio_lm.text_model.model.lm_head.weight',v['state_dict']['audio_lm.text_model.model.lm_head.weight'].clone()+1)):
            bad=copy.deepcopy(good);mutate(bad);torch.save(bad,path)
            with patch.object(initialization,'construct',side_effect=fixture_constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
                with self.assertRaises(ValueError):model.build(args,torch.device('cpu'))
        torch.save(dict(good,schema_version=451,route='project-training'),path)
        with self.assertRaisesRegex(ValueError,'SHA256'):model.build(args,torch.device('cpu'))


    def test_fresh_initial_forward_and_gradients_equal_original_stage1(self):
        from samsone356m_mesh_l14_28x2 import model as parent,contract as pc,initialization as pi
        path=self.folder/'released.ckpt';published_fixture(self.text,path)
        wrapped,_,_=build_fixture_bundle(self.text,path)
        args=SimpleNamespace(checkpoint=path,text_model_dir=str(self.text))
        with patch.object(pi,'construct',side_effect=fixture_constructor),patch.object(pc,'PUBLISHED_SHA256',contract.identity(path)['sha256']):
            reference,_,_=parent.build(args,torch.device('cpu'))
        for n,p in reference.state_dict().items():self.assertTrue(torch.equal(p,wrapped.state_dict()[n]),n)
        a=wrapped(batch([10,20,30,0]));b=reference(batch([10,20,30,0]))
        self.assertTrue(torch.equal(a,b));a.backward();b.backward()
        for n,p in wrapped.named_parameters():
            if p.requires_grad:self.assertTrue(torch.equal(p.grad,dict(reference.named_parameters())[n].grad),n)


    def test_v3_three_sources_original_slots_no_audio_admission_or_500_limit(self):
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=fixture(self.folder,9)
        with small_contract(),patch.object(AudioAuditor,'stat',side_effect=AssertionError('no admission audio stat')),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no admission decode')):
            index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        self.assertEqual(len(records),9)
        self.assertEqual(set(records.seal['source_counts']),{'AudioCaps','AVQA','ADQA'})
        original=list(__import__('mizar_s3_data_prepare.io_utils',fromlist=['iter_rows']).iter_rows(f.output/'train.json'))
        for i,row in enumerate(original):
            expected=data.encode_record(row,data.text_dataset(self.tokenizer))
            self.assertEqual(records[i]['post'],expected['post'])
            self.assertEqual(records[i]['response'],expected['response'])
            self.assertEqual(records[i]['view'],{'audiomcq':'audiomcq_mcq','avqa':'avqa_direct','adqa':'adqa_direct'}[row['source']])
        wrapped,instance,_=tiny_bundle(self.text)
        for source,index in records.seal['probe_rows'].items():
            item=data.AudioDataset(records,instance)[index]
            probe=model.source_probe(wrapped,data.collate([item],self.tokenizer))
            self.assertEqual(probe['layer_trace'],list(contract.TRACE))
        row=dict(original[0],answer='a train is moving. '*160)
        encoded=data.encode_record(row,data.text_dataset(self.tokenizer))
        self.assertGreater(52+len(encoded['post']),500)
        with self.assertRaisesRegex(ValueError,'no truncation'):
            data.encode_record(dict(row,answer='word '*9000),data.text_dataset(self.tokenizer))

    def test_cpu_admission_only_published_and_s2_metadata_json_roundtrip(self):
        from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import initialization
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=fixture(self.folder,9);path=self.folder/'released.ckpt';published_fixture(self.text,path)
        args=SimpleNamespace(data_dir=f.output,checkpoint=path,text_model_dir=str(self.text),
            whisper_dir=str(common.WHISPER_CONFIG_DIR),output_root=self.folder/'out',index_cache_root=self.folder/'cache',
            config_output=self.folder/'admission.json',resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        with patch.object(initialization,'construct',side_effect=fixture_constructor),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch.object(AudioAuditor,'stat',side_effect=AssertionError('no CPU audio scan')),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no CPU decode')):
            config=preflight.prepare(args)
        self.assertEqual(config['contract']['geometry']['rows'],9)
        self.assertEqual(config['contract']['initialization'],contract.identity(path))
        self.assertNotIn('base_initialization',config['contract']);self.assertNotIn('base_checkpoint',config)
        self.assertNotIn('stage1_transfer',config['model_audit']);self.assertEqual(config['resume_step'],0)
        self.assertEqual(contract.load_sealed(args.config_output)['contract'],config['contract'])



    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-mesh-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)
        self.small=self.enterContext(small_contract())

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
        prod=contract.geometry(272824)
        self.assertEqual((prod['total_steps'],prod['warmup_steps'],prod['last_update_rows']),(4264,214,56))
        for role,peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0,prod,role),1e-6)
            self.assertEqual(contract.lr_at(213,prod,role),peak)
            self.assertAlmostEqual(contract.lr_at(4263,prod,role),peak*.1,places=14)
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



    def test_checkpoint_rejects_foreign_schema_bad_moments_and_named_lr(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,2);opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        value=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(value,wrapped,opt,c),1)
        for mutate in (lambda x:x.update(schema_version=457),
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
        config=dict(config,test_small_contract=True)
        if mode != 'reference':
            config.update(test_stage_root=str(self.folder/f'job-stage-{time.time_ns()}'),test_stage_token='cpu-test-owner')
        path=self.folder/'config.json';path.write_text(json.dumps(config))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_mesh_adqa1000_cpu_worker.py'),str(path)]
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
        source_path=self.folder/'released.ckpt'
        published_fixture(self.text,source_path)
        g=contract.geometry(33,2,4,4)
        c=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],
            dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        config=dict(contract=c,index_dir=str(index),data_dir=str(f.filtered),text_model_dir=str(self.text),
            output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,
            test_published_checkpoint=str(source_path))
        self.launch(config)
        full_run=Path(config['output_root'])/'formal'
        metrics=[json.loads(line) for line in (full_run/'metrics.jsonl').read_text().splitlines()]
        self.assertTrue(any(r['audio_read_mode']=='local' for r in metrics))
        probes=json.loads((full_run/'config_audit.json').read_text())['source_probes']
        self.assertIn('ADQA:s2:adqa_direct',probes)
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
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((contract.ROOT/'run_samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_3090.sh').read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for value in ('physical32 logical47 slots5 routers6 params28830','GBS128 micro4 GA4','microbatch_mean_CE','samsone_356m_model_bf16.ckpt','projector3e-5 LM5e-5 routers1e-4','released_init fresh_original_routers skip_project_stage1'):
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
        for value in ('--nproc_per_node=8','samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000.train','--cleanup','--token'):
            self.assertIn(value,calls)

    def test_all_lr_positions_sampling_and_unchanged_model_optimizer_training(self):
        from samsone356m_mesh_l14_28x2_stage2_from_released import contract as parent,train as pt
        self.assertEqual(contract.geometry(272824),parent.geometry(272824))
        self.assertEqual(contract.ROUTER_INIT_BIAS,parent.ROUTER_INIT_BIAS)
        for i in range(4265):self.assertEqual(contract.lrs_at(i,contract.geometry(272824)),parent.lrs_at(i,parent.geometry(272824)))
        for epoch in range(2):
            self.assertEqual(train.epoch_order(272824,epoch),pt.epoch_order(272824,epoch))
        for name in ('model.py','recurrent.py','initialization.py','optimization.py','checkpoint.py','train.py','native_text.py','native_preprocessing.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(parent.PACKAGE/name).read_bytes(),name)
        left={k:v for k,v in contract.RECIPE.items() if k not in ('route','training_data_format','sequence')}
        right={k:v for k,v in parent.RECIPE.items() if k not in ('route','training_data_format','sequence')}
        self.assertEqual(left,right)

    def test_checkpoint_cross_route_and_learned_router_resume(self):
        from samsone356m_mesh_l14_28x2_stage2 import checkpoint as parent
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,2);opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        for schema,stage in ((457,'MESH_STAGE2_FROM_RELEASED'),(451,'MESH'),(454,'MESH_STAGE2'),(456,'MESH_AGGRESSIVE_STAGE2')):
            bad=copy.deepcopy(saved);bad.update(schema_version=schema,stage=stage)
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,c)
        with self.assertRaises(ValueError):parent.validate(saved,wrapped,opt,c)
        restored,_,_=tiny_bundle(self.text);fresh=optimization.build_optimizer(restored,g)
        checkpoint.validate(saved,restored,fresh,c);restored.load_state_dict(saved['state_dict'],strict=True);fresh.load_state_dict(saved['optimizer'])
        for name,r in restored.audio_lm.text_model.model.model.routers.items():
            self.assertTrue(torch.equal(r.weight,wrapped.audio_lm.text_model.model.model.routers[name].weight))
            self.assertTrue(bool(r.weight.ne(0).any()))
        self.assertTrue(torch.equal(restored(batch([10,20,0])),wrapped(batch([10,20,0]))))

    def test_actual_full1000_v3_contract_without_original_inputs_or_audio(self):
        from test_samsone_s2_adqa_upgrade import UpgradeTests
        from samsone_s2_data_prepare.audio import AudioAuditor
        from samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000 import dataset_contract as dc
        UpgradeTests.setUpClass()
        try:
            case=UpgradeTests('test_full_pipeline_preserves_parent_and_exact_original_row_positions')
            case.setUp()
            try:
                case.run_upgrade()
                # Production1000/3000 artifact; originals deliberately unavailable.
                import shutil
                shutil.rmtree(case.source)
                case.ann.unlink();(case.adqa/'eval.jsonl').unlink()
                with patch.object(dc,'COUNT',1000),patch.object(dc,'ADQA_ROWS',3000),\
                     patch.object(AudioAuditor,'stat',side_effect=AssertionError('no audio stat')):
                    seal=data.verify_dataset(case.output)
                self.assertEqual(seal['rows'],1203)
            finally:case.doCleanups()
        finally:UpgradeTests.tearDownClass()

    def test_v3_rejects_old_format_broken_map_proofs_and_resealed_gold(self):
        from mizar_s3_data_prepare.io_utils import iter_rows,write_json
        from test_samsone_s2_adqa_upgrade import reseal
        f=fixture(self.folder,9)
        with self.assertRaisesRegex(ValueError,'v3'):data.verify_dataset(f.parent.output)
        original=(f.output/'train.json').read_bytes()
        rows=list(iter_rows(f.output/'train.json'))
        adqa=next(r for r in rows if r['source']=='adqa')
        adqa['gold_option_index']=(adqa['gold_option_index']+1)%len(adqa['choices'])
        write_json(f.output/'train.json',rows);reseal(f.output,'train.json')
        with self.assertRaisesRegex(ValueError,'ADQA supervision'):data.verify_dataset(f.output)
        (f.output/'train.json').write_bytes(original);reseal(f.output,'train.json')
        paths=json.loads((f.output/'audio_path_map.json').read_text())
        adqa=next(r for r in iter_rows(f.output/'train.json') if r['source']=='adqa')
        paths[adqa['sample_key']]['resolved_path']=str(self.folder/'wrong.wav')
        write_json(f.output/'audio_path_map.json',paths);reseal(f.output,'audio_path_map.json')
        with self.assertRaisesRegex(ValueError,'ADQA map'):data.verify_dataset(f.output)

    def test_three_source_staging_local_read_matches_shared_and_namespace_is_private(self):
        f=fixture(self.folder,9);index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        wrapped,instance,_=tiny_bundle(self.text)
        root=self.folder/'stage';dataset=data.AudioDataset(records,instance,root)
        representatives={records[i]['source_dataset']:i for i in range(len(records))}
        before={source:dataset[i][1] for source,i in representatives.items()}
        with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging,'remaining_memory',return_value=None),\
             patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)):
            stager=staging.Stager(records,root,'private-owner',2)
            stager.thread.join()
            self.assertIsNone(stager.error);self.assertTrue(stager.complete)
            self.assertEqual(set(representatives),{'AudioCaps','AVQA','ADQA'})
            self.assertTrue(all(records[i]['path'] in stager.entries for i in representatives.values()))
            dataset.local=True
            for source,i in representatives.items():
                item,features=dataset[i]
                for k in features:self.assertTrue(torch.equal(before[source][k],features[k]),source)
                self.assertEqual(Path(item['path']).read_bytes(),(root/staging.local_name(item['path'])).read_bytes())
            stager.close();staging.cleanup(root,'private-owner')
        with self.assertRaises(ValueError):staging.validate_root(Path('/dev/shm/samsone356m_mesh_direct_s2_old'))

    def test_v3_native_old_rows_tokens_and_unchanged_loss_model_against_parent(self):
        from samsone356m_mesh_l14_28x2_stage2_from_released import data as old_data
        from mizar_s3_data_prepare.io_utils import iter_rows
        f=fixture(self.folder,9)
        current=data.text_dataset(self.tokenizer);old=old_data.text_dataset(self.tokenizer)
        for row in iter_rows(f.output/'train.json'):
            if row['source']!='adqa':self.assertEqual(data.encode_record(row,current),old_data.encode_record(row,old))
        # All new slots pass unchanged native target EOS CE; no option-loss path.
        for raw in f.adqa:
            from samsone_s2_adqa_upgrade.schema import adapt_adqa
            from mizar_s3_data_prepare.io_utils import digest
            row=adapt_adqa(raw,0,f.adqa_root,digest)
            left=data.encode_record(row,current);right=old_data.encode_record(row,old)
            self.assertEqual(left,right)
