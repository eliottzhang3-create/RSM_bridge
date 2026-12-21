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
import importlib
RANGES={'l10_24':(10,24,481),'l10_28':(10,28,482),'l14_24':(14,24,483)}

def configure(variant):
    global VARIANT,PACKAGE,EXPECTED_START,EXPECTED_END,EXPECTED_SCHEMA
    VARIANT=variant;EXPECTED_START,EXPECTED_END,EXPECTED_SCHEMA=RANGES[variant]
    PACKAGE='samsone356m_mesh_'+variant+'x2_stage2_from_released'
    for name in ('contract','model','recurrent','data','optimization','checkpoint','preflight','train','staging','smoke'):
        globals()[name]=importlib.import_module(PACKAGE+'.'+name)

from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture

def fixture(folder,rows=9):
    f=training_fixture(folder,rows);f.filtered=f.output;return f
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
    initialization=importlib.import_module(PACKAGE+'.initialization')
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
    def test_actual_range_shared_layers_router_order_and_single_exit_eager_sdpa(self):
        from collections import Counter
        expected=tuple(range(EXPECTED_START-1))+tuple(range(EXPECTED_START-1,EXPECTED_END))*2+tuple(range(EXPECTED_END,32))
        self.assertEqual(contract.SCHEMA,EXPECTED_SCHEMA)
        self.assertEqual(contract.TRACE,expected)
        self.assertEqual(contract.RECIPE['core_start_layer'],EXPECTED_START)
        self.assertEqual(contract.RECIPE['core_end_layer'],EXPECTED_END)
        reference=None
        for implementation in ('eager','sdpa'):
            wrapped,_,_=tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
            core.config._attn_implementation=implementation;core.audit_mode=True
            with torch.no_grad():
                for router in core.routers.values():router.weight.normal_(0,.03)
            events=[];objects={};handles=[]
            def layer_hook(index):
                def hook(module,args,output):
                    events.append(index);objects.setdefault(index,[]).append(tuple(id(p) for p in module.parameters()))
                return hook
            for i,layer in enumerate(core.layers):handles.append(layer.register_forward_hook(layer_hook(i)))
            def tag(name):
                def hook(*args):events.append(name)
                return hook
            for name,router in core.routers.items():handles.append(router.register_forward_hook(tag(name)))
            handles.append(core.norm.register_forward_hook(tag('norm')))
            handles.append(wrapped.audio_lm.text_model.model.lm_head.register_forward_hook(tag('head')))
            try:loss=wrapped(batch([10,20,30,0]))
            finally:
                for handle in handles:handle.remove()
            wanted=[*range(EXPECTED_START-1),'write_pre','read_pre',
                *range(EXPECTED_START-1,EXPECTED_END),'write_0','read_0',
                *range(EXPECTED_START-1,EXPECTED_END),'write_1','read_final',
                *range(EXPECTED_END,32),'norm','head']
            self.assertEqual(events,wanted)
            self.assertEqual(Counter(i for i in events if type(i) is int),Counter(expected))
            self.assertEqual(len(core.layers),32)
            for calls in objects.values():self.assertTrue(all(ids==calls[0] for ids in calls))
            a=core.last_audit
            for name in ('write_pre','read_pre'):self.assertTrue(torch.equal(a[name+'_query'],a['prelude_output']))
            for i in range(2):
                for name in (f'write_{i}','read_0' if i==0 else 'read_final'):
                    self.assertTrue(torch.equal(a[name+'_query'],a[f'core{i}_input']))
                before=a['memory_pre' if i==0 else 'memory_0']
                addition=a[f'core{i}_output'].unsqueeze(1)*a[f'write_{i}_weights'].transpose(1,2).unsqueeze(-1)
                torch.testing.assert_close(a[f'memory_{i}'],before+addition,rtol=0,atol=0)
            self.assertEqual(len(core.routers),6)
            self.assertFalse(any('final_read_output' in n for n in wrapped.state_dict()))
            # New forwards rebuild memory; no residual transient state leaks.
            repeated=wrapped(batch([10,20,30,0]))
            torch.testing.assert_close(loss,repeated,rtol=0,atol=0)
            if reference is not None:torch.testing.assert_close(loss,reference,rtol=1e-5,atol=1e-6)
            reference=loss.detach()

    def test_route_staging_prefix_and_code_identity_binds_wrapper(self):
        prefix=f'samsone356m_mesh_core_{VARIANT}_s2_'
        # Lexical POSIX path semantics, without reading or creating /dev/shm.
        from pathlib import PurePosixPath
        class SafePath(PurePosixPath):
            def is_symlink(self):return False
            def resolve(self):return self
        with patch.object(staging,'Path',SafePath):
            self.assertEqual(str(staging.validate_root('/dev/shm/'+prefix+'owned')),'/dev/shm/'+prefix+'owned')
            for key in RANGES:
                if key!=VARIANT:
                    with self.assertRaises(ValueError):staging.validate_root('/dev/shm/samsone356m_mesh_core_'+key+'_s2_owned')
            with self.assertRaises(ValueError):staging.validate_root('/dev/shm/samsone356m_mesh_direct_s2_owned')
        wrapper=contract.ROOT/('run_'+PACKAGE+'_3090.sh')
        self.assertIn(wrapper, list(contract.PACKAGE.parent.glob('run_'+PACKAGE+'_3090.sh')))
        before=contract.code_identity();read=Path.read_bytes
        def changed(path):return read(path)+(b'\n# probe\n' if path==wrapper else b'')
        with patch.object(Path,'read_bytes',changed):self.assertNotEqual(before,contract.code_identity())

    def test_published_bf16_complete_load_fresh_routers_and_empty_optimizer(self):
        initialization=importlib.import_module(PACKAGE+'.initialization')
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
        initialization=importlib.import_module(PACKAGE+'.initialization')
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




    def test_sealed_s2_original_recording_maps_and_no_audio_admission_or_500_limit(self):
        from test_samsone_s2_data_prepare import Fixture
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=Fixture(self.folder);f.rows=f.rows[:2]
        # Long but valid direct S2 answer; old500 code would reject it.
        row=f.rows[0];row['choices'][0]='a train is moving. '*160
        row['gold_choice']=row['choices'][0];row['answer']='a) '+row['gold_choice']
        row['input']=row['question']+' '+' '.join(f'{c}) {x}' for c,x in zip('abcd',row['choices']))
        f.histories[0]['choices']=copy.deepcopy(row['choices'])
        f.save();f.run()
        with patch.object(AudioAuditor,'stat',side_effect=AssertionError('no admission audio stat')),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no admission decode')):
            index=data.build_index(f.output,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        self.assertEqual(len(records),2);self.assertGreater(records.seal['max_sequence_tokens'],500)
        expected=[str(f.mcqwav.resolve()),str(f.avwav.resolve())]
        self.assertEqual([records[i]['path'] for i in range(2)],expected)
        self.assertTrue(all('chunk' not in records[i]['path'] for i in range(2)))
        wrapped,instance,_=tiny_bundle(self.text)
        item=data.AudioDataset(records,instance)[records.seal['longest_row']]
        b=data.collate([item],self.tokenizer)
        probe=model.source_probe(wrapped,b)
        self.assertGreater(probe['sequence_tokens'],500)
        self.assertEqual(probe['layer_trace'],list(contract.TRACE))
        encoded=data.encode_record(f.rows[0],data.text_dataset(self.tokenizer))
        self.assertEqual(item[0]['post'],encoded['post']);self.assertEqual(item[0]['response'],encoded['response'])
        with self.assertRaisesRegex(ValueError,'no truncation'):
            data.encode_record(dict(f.rows[0],answer='word '*9000),data.text_dataset(self.tokenizer))

    def test_cpu_admission_only_published_and_s2_metadata_json_roundtrip(self):
        initialization=importlib.import_module(PACKAGE+'.initialization')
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
        h=blocks(h,range(EXPECTED_START-1));slots=write(h,route('write_pre',h));h=read(route('read_pre',h))
        for i in range(2):
            entry=h;value=blocks(entry,range(EXPECTED_START-1,EXPECTED_END))
            slots=write(value,route(f'write_{i}',entry))
            h=read(route('read_0' if i==0 else 'read_final',entry))
        expected=core.norm(blocks(h,range(EXPECTED_END,32)))*valid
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
        path=self.folder/'config.json';path.write_text(json.dumps(dict(config,test_variant=VARIANT)))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_mesh_core_range_cpu_worker.py'),str(path)]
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
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((contract.ROOT/('run_'+PACKAGE+'_3090.sh')).read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for value in (f'physical32 logical{32+EXPECTED_END-EXPECTED_START+1} slots5 routers6 params28830','GBS128 micro4 GA4','microbatch_mean_CE','samsone_356m_model_bf16.ckpt','projector3e-5 LM5e-5 routers1e-4','released_init fresh_original_routers skip_project_stage1'):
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
        for value in ('--nproc_per_node=8',PACKAGE+'.train','--cleanup','--token'):
            self.assertIn(value,calls)

    def test_all_s2_lr_positions_sampling_and_copied_core_match_parents(self):
        import math
        from samsone356m_mesh_l14_28x2 import contract as stage1
        from samsone356m_mesh_l14_28x2_stage2 import contract as s2,train as s2train,data as s2data
        g=contract.geometry(272824)
        self.assertEqual(contract.PEAKS,stage1.PEAKS)
        self.assertEqual(contract.ROUTER_INIT_BIAS,stage1.ROUTER_INIT_BIAS)
        for i in range(g['total_steps']+1):
            for role,peak in stage1.PEAKS.items():
                k=min(i,g['total_steps']-1)
                expected=1e-6+(peak-1e-6)*k/213 if k<214 else peak*(.1+.9*(1+math.cos(math.pi*(k-213)/4050))/2)
                self.assertAlmostEqual(contract.lr_at(i,g,role),expected,places=17)
                self.assertEqual(contract.lr_at(i,g,role),stage1.lr_at(i,g,role))
        for epoch in range(2):
            order=train.epoch_order(g['rows'],epoch);self.assertEqual(order,s2train.epoch_order(g['rows'],epoch))
            for update in range(g['steps_per_epoch']):
                for rank in range(8):self.assertEqual(train.update_indices(order,update,rank,g),s2train.update_indices(order,update,rank,g))
        for name in ('data.py','optimization.py','initialization.py','native_text.py','native_preprocessing.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(s2.PACKAGE/name).read_bytes(),name)
        f=fixture(self.folder,9)
        left=data.Records(data.build_index(f.output,self.text,self.folder/'new-index'))
        right=s2data.Records(s2data.build_index(f.output,self.text,self.folder/'old-index'))
        try:self.assertEqual([left[i] for i in range(9)],[right[i] for i in range(9)])
        finally:left.close();right.close()

    def test_checkpoint_cross_route_and_learned_router_resume(self):
        from samsone356m_mesh_l14_28x2_stage2 import checkpoint as parent
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,2);opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        for schema,stage in ((451,'MESH'),(454,'MESH_STAGE2'),(456,'MESH_AGGRESSIVE_STAGE2'),(457,'MESH_STAGE2_FROM_RELEASED'),(469,'MESH_FINAL_READ_OUTPUT_STAGE2')):
            bad=copy.deepcopy(saved);bad.update(schema_version=schema,stage=stage)
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,c)
        with self.assertRaises(ValueError):parent.validate(saved,wrapped,opt,c)
        restored,_,_=tiny_bundle(self.text);fresh=optimization.build_optimizer(restored,g)
        checkpoint.validate(saved,restored,fresh,c);restored.load_state_dict(saved['state_dict'],strict=True);fresh.load_state_dict(saved['optimizer'])
        for name,r in restored.audio_lm.text_model.model.model.routers.items():
            self.assertTrue(torch.equal(r.weight,wrapped.audio_lm.text_model.model.model.routers[name].weight))
            self.assertTrue(bool(r.weight.ne(0).any()))
        self.assertTrue(torch.equal(restored(batch([10,20,0])),wrapped(batch([10,20,0]))))
