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
from samsone356m_nonloop_baseline_stage2 import contract,model,data,optimization,checkpoint,preflight,train,staging,smoke
from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture

def fixture(folder,rows=9):
    f=training_fixture(folder,rows);f.filtered=f.output;return f
from samsone_spri_nonloop_gradient_reference import batch
ROOT=Path(__file__).resolve().parents[1]

def source_fixture(text,path,published_sha=None):
    """Tiny real trained parent state under synthetic complete23086 metadata; no production file."""
    from samsone356m_nonloop_baseline import checkpoint as pc,contract as parent,optimization as po,model as pm
    from test_samsone356m_nonloop import tiny_bundle as source_bundle
    wrapped,instance,audit=source_bundle(text)
    g=parent.geometry(1477384);opt=po.build_optimizer(wrapped,g)
    opt.zero_grad(set_to_none=True)
    wrapped(batch([10,20,30,0])).backward()
    torch.nn.utils.clip_grad_norm_([p for p in wrapped.parameters() if p.requires_grad],1.)
    opt.step();po.set_lrs(opt,23086,g)
    # Explicit fixture: production-shape completion metadata with tiny real trained parameters.
    for state in opt.state.values():state['step'].fill_(23086)
    c=dict(recipe=parent.RECIPE,geometry=g,context_limit=8192,
        initialization={'sha256':published_sha or contract.PUBLISHED_SHA256},code='explicit tiny-parent completion fixture')
    value=pc.payload(wrapped,opt,c,23086,[checkpoint.rng_state(torch.device('cpu')) for _ in range(8)],pm.frozen_digest(wrapped))
    pc.validate(value,wrapped,opt,c,allow_complete=True)
    torch.save(value,path)
    return wrapped,instance,value

def tiny_bundle(text):
    native,instance,audit=parent_bundle(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    return model.TrainingModel(native),instance,audit

def local_update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

class Tests(unittest.TestCase):
    def test_native32_objects_direct_forward_gradients_and_freeze_policy(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        native,instance,_=parent_bundle(self.text,wrap=False)
        native.text_model.model.config.max_position_embeddings=8192
        native.float().eval()
        for module in native.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
        before={n:p.clone() for n,p in native.state_dict().items()}
        objects=dict(native.named_parameters());decoder=native.text_model.model.model
        b=batch([10,20,30,0])
        with torch.no_grad():expected,_=native(**b,max_tokens=None)
        wrapped=model.TrainingModel(native)
        self.assertIs(type(decoder),LlamaModel);self.assertIs(decoder,native.text_model.model.model)
        self.assertEqual(set(before),set(native.state_dict()))
        self.assertTrue(all(torch.equal(p,native.state_dict()[n]) for n,p in before.items()))
        for n,p in objects.items():self.assertIs(p,dict(native.named_parameters())[n])
        captured={}
        def observe(_m,_args,out):captured['logits']=out.logits.detach().clone()
        handle=native.text_model.model.register_forward_hook(observe)
        try:
            with torch.no_grad():actual=wrapped(b)
        finally:handle.remove()
        self.assertTrue(torch.equal(actual,expected.loss))
        self.assertTrue(torch.equal(captured['logits'],expected.logits))
        probe=model.source_probe(wrapped,b)
        self.assertEqual(probe['layer_trace'],list(range(32)))
        frozen=model.frozen_digest(wrapped)
        opt=optimization.build_optimizer(wrapped,contract.geometry(272824))
        _,grads=local_update(wrapped,[b],[True],opt)
        self.assertTrue(all(v>0 for v in grads['roles'].values()))
        self.assertEqual(frozen,model.frozen_digest(wrapped))
        self.assertTrue(all(p.grad is None for p in wrapped.parameters() if not p.requires_grad))
        self.assertFalse(any('router' in n or 'lora' in n or 'reentry' in n for n in wrapped.state_dict()))
        self.assertIs(native.text_model.embedding_layer.weight,native.text_model.model.lm_head.weight)

    def test_production960_native_meta_inventory_no_added_parameters(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import LlamaModel
        config=LlamaConfig.from_pretrained(contract.PACKAGE/'assets/smollm2-360m',local_files_only=True)
        config.vocab_size=34111
        with torch.device('meta'):lm=LlamaForCausalLM(config)
        self.assertIs(type(lm.model),LlamaModel)
        self.assertEqual(len(lm.model.layers),32)
        self.assertEqual((config.hidden_size,config.intermediate_size,config.num_attention_heads,config.num_key_value_heads),(960,2560,15,5))
        self.assertEqual(contract.RECIPE['added_parameters'],0)
        self.assertEqual(contract.TRACE,tuple(range(32)))
        self.assertFalse(any('router' in n for n in lm.state_dict()))

    def test_mesh_stage2_matching_full_update_lrs_wd_geometry_and_sampling(self):
        from samsone356m_mesh_l14_28x2_stage2 import contract as mesh,train as mesh_train
        g=contract.geometry(272824)
        self.assertEqual(g,mesh.geometry(272824))
        self.assertEqual(contract.DEFAULT_DATA,mesh.DEFAULT_DATA)
        for role in contract.PEAKS:
            self.assertEqual(contract.PEAKS[role],mesh.PEAKS[role])
            self.assertEqual(contract.DECAYS[role],mesh.DECAYS[role])
            for completed in range(g['total_steps']):
                self.assertEqual(contract.lr_at(completed,g,role),mesh.lr_at(completed,g,role))
        for key in ('dtype','autocast','tf32','grad_scaler','dropout','gradient_clipping','use_cache',
                    'gradient_checkpointing','frozen','initial_lr','final_lr_fraction','warmup_ratio',
                    'schedule','loss','sequence','max_sequence_tokens','truncation','audio','sampling','staging'):
            self.assertEqual(contract.RECIPE[key],mesh.RECIPE[key],key)
        for epoch in range(2):
            order=train.epoch_order(272824,epoch)
            self.assertEqual(order,mesh_train.epoch_order(272824,epoch))
            for update in (0,1,g['steps_per_epoch']-1):
                for rank in range(8):self.assertEqual(train.update_indices(order,update,rank,g),mesh_train.update_indices(order,update,rank,g))
            tail=[i for rank in range(8) for ids in train.update_indices(order,g['steps_per_epoch']-1,rank,g) for i in ids]
            self.assertEqual(len(tail),56);self.assertEqual(set(tail),set(order[-56:]))

    def test_mesh_stage2_complete_s2_text_index_records_match_and_source_reader_exact(self):
        from samsone356m_mesh_l14_28x2_stage2 import data as mesh_data,contract as mesh
        self.assertEqual((contract.PACKAGE/'data.py').read_bytes(),(mesh.PACKAGE/'data.py').read_bytes())
        f=fixture(self.folder,9)
        from samsone_s2_data_prepare.audio import AudioAuditor
        with patch.object(AudioAuditor,'stat',side_effect=AssertionError('no admission stat')),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no admission decode')):
            ia=data.build_index(f.output,self.text,self.folder/'base-cache')
            ib=mesh_data.build_index(f.output,self.text,self.folder/'mesh-cache')
        a,b=data.Records(ia),mesh_data.Records(ib)
        self.addCleanup(a.close);self.addCleanup(b.close)
        self.assertEqual(len(a),len(b))
        for i in range(len(a)):self.assertEqual(a[i],b[i])
        for name in ('rows','max_sequence_tokens','longest_row','source_counts','probe_rows','staging'):
            self.assertEqual(a.seal[name],b.seal[name],name)

    def test_stage1_model_only_transfer_inherits_all_learned_values_and_preserves_rng(self):
        from samsone356m_nonloop_baseline_stage2 import stage1_source
        path=self.folder/'stage1-23086.ckpt'
        source,_,saved=source_fixture(self.text,path)
        destination,_,_=tiny_bundle(self.text)
        rng=checkpoint.rng_state(torch.device('cpu'))
        with patch('torch.optim.AdamW',side_effect=AssertionError('source transfer must not construct optimizer')):
            transfer=stage1_source.restore_stage1(destination,str(path))
        after=checkpoint.rng_state(torch.device('cpu'))
        self.assertEqual(rng['python'],after['python']);self.assertTrue(torch.equal(rng['torch'],after['torch']))
        self.assertTrue(torch.equal(rng['numpy'][1],after['numpy'][1]))
        self.assertEqual(rng['numpy'][2:],after['numpy'][2:])
        for n,p in source.state_dict().items():self.assertTrue(torch.equal(p,destination.state_dict()[n]),n)
        with torch.no_grad():self.assertTrue(torch.equal(source(batch([10,20,0])),destination(batch([10,20,0]))))
        self.assertTrue(transfer['all_values_exact']);self.assertTrue(transfer['native32_state_inherited'])
        for key in ('optimizer_loaded','scheduler_loaded','rng_loaded','data_cursor_loaded'):self.assertFalse(transfer[key])
        opt=optimization.build_optimizer(destination,contract.geometry(272824))
        self.assertFalse(opt.state);self.assertTrue(all(g['lr']==1e-6 for g in opt.param_groups))

    def test_source_model_rejects_wrong_schema_route_partial_freeze_tie_and_inventory(self):
        from samsone356m_nonloop_baseline_stage2 import stage1_source
        path=self.folder/'source.ckpt';_,_,saved=source_fixture(self.text,path)
        mutations=[lambda v:v.update(schema_version=451),lambda v:v.update(route='foreign'),
            lambda v:v.update(total_step=23085),lambda v:v.update(cursor=[1,11542]),
            lambda v:v['state_dict'].pop(next(n for n in v['state_dict'] if '.model.layers.13.self_attn.q_proj.weight' in n)),
            lambda v:v['state_dict']['audio_lm.sep_token'].add_(1),
            lambda v:v['state_dict'].__setitem__('audio_lm.text_model.model.lm_head.weight',v['state_dict']['audio_lm.text_model.model.lm_head.weight'].clone()+1),
            lambda v:v['optimizer_inventory'][0].pop()]
        for change in mutations:
            bad=copy.deepcopy(saved);change(bad);torch.save(bad,path)
            destination,_,_=tiny_bundle(self.text)
            with self.assertRaises(ValueError):stage1_source.restore_stage1(destination,path)

    def test_build_uses_source_checkpoint_and_separate_published_reference_without_reset(self):
        from samsone356m_nonloop_baseline_stage2 import initialization,stage1_source
        base=self.folder/'published-reference.ckpt';base.write_bytes(b'explicit offline constructor fixture')
        source_path=self.folder/'stage1.ckpt';pubsha=contract.identity(base)['sha256']
        source,_,saved=source_fixture(self.text,source_path,pubsha)
        calls=[]
        def constructor(args,**kw):
            self.assertEqual(Path(args.checkpoint),base);calls.append(str(args.checkpoint))
            native,instance,audit=parent_bundle(self.text,wrap=False)
            native.text_model.model.config.max_position_embeddings=8192
            return instance,dict(audit,checkpoint_sha256=pubsha)
        args=SimpleNamespace(checkpoint=str(source_path),base_checkpoint=base,text_model_dir=str(self.text))
        with patch.object(initialization,'construct',side_effect=constructor),patch.object(contract,'PUBLISHED_SHA256',pubsha),patch.object(stage1_source,'PUBLISHED_SHA256',pubsha):
            wrapped,_,audit=model.build(args,torch.device('cpu'))
        self.assertEqual(len(calls),1)
        self.assertEqual(audit['checkpoint_sha256'],contract.identity(source_path)['sha256'])
        self.assertFalse(audit['optimizer_created'])
        for n,p in source.state_dict().items():self.assertTrue(torch.equal(p,wrapped.state_dict()[n]),n)
        self.assertFalse(optimization.build_optimizer(wrapped,contract.geometry(272824)).state)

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

    def test_cpu_admission_real_source_transfer_and_s2_metadata_without_source_data_access(self):
        from samsone356m_nonloop_baseline_stage2 import initialization,stage1_source
        from samsone_s2_data_prepare.audio import AudioAuditor
        f=fixture(self.folder,9)
        base=self.folder/'base.ckpt';base.write_bytes(b'offline source construction fixture')
        source_path=self.folder/'source.ckpt';sha=contract.identity(base)['sha256']
        source_fixture(self.text,source_path,sha)
        args=SimpleNamespace(data_dir=f.output,checkpoint=source_path,base_checkpoint=base,
            text_model_dir=str(self.text),whisper_dir=str(common.WHISPER_CONFIG_DIR),output_root=self.folder/'out',
            index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',
            resume_checkpoint=None,job_memory_gib=256,stage_workers=2,loader_workers=2)
        def construct(args,**kw):
            self.assertEqual(Path(args.checkpoint),base)
            native,instance,audit=parent_bundle(self.text,wrap=False)
            native.text_model.model.config.max_position_embeddings=8192
            return instance,dict(audit,checkpoint_sha256=sha)
        with patch.object(initialization,'construct',side_effect=construct),patch.object(contract,'PUBLISHED_SHA256',sha),patch.object(stage1_source,'PUBLISHED_SHA256',sha),\
             patch.object(AudioAuditor,'stat',side_effect=AssertionError('no CPU audio scan')),\
             patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no CPU audio decode')):
            config=preflight.prepare(args)
        self.assertEqual(config['contract']['geometry']['rows'],9)
        self.assertEqual(config['contract']['initialization'],contract.identity(source_path))
        self.assertEqual(config['contract']['base_initialization'],contract.identity(base))
        self.assertEqual(config['resume_step'],0)
        self.assertTrue(config['model_audit']['stage1_transfer']['all_values_exact'])


    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-mesh-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)




    def test_microbatch_mean_objective_and_three_curves_not_global_token_ce(self):
        wrapped,_,_=tiny_bundle(self.text);reference=copy.deepcopy(wrapped);g=contract.geometry(100,1,1,2)
        opt=optimization.build_optimizer(wrapped,g);refopt=optimization.build_optimizer(reference,g)
        items=[batch([10,20,0]),batch([10,30,40,50,60,0])]
        losses=[reference(b) for b in items];objective=sum(losses)/2
        objective.backward();torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.);refopt.step()
        loss,_=local_update(wrapped,items,[True,True],opt)
        self.assertAlmostEqual(loss,float(objective.detach()),places=5)
        weighted=(float(losses[0].detach())*2+float(losses[1].detach())*5)/7
        self.assertGreater(abs(loss-weighted),1e-7)
        for n,p in wrapped.named_parameters():torch.testing.assert_close(p,dict(reference.named_parameters())[n],rtol=2e-5,atol=2e-7,msg=n)
        prod=contract.geometry(272824)
        self.assertEqual((prod['total_steps'],prod['warmup_steps'],prod['last_update_rows']),(4264,214,56))
        for role,peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0,prod,role),1e-6)
            self.assertEqual(contract.lr_at(213,prod,role),peak)
            self.assertAlmostEqual(contract.lr_at(4263,prod,role),peak*.1,places=14)
        ids=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(opt.param_groups),4)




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
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_nonloop_stage2_cpu_worker.py'),str(path)]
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
        source_path=self.folder/'stage1-source.ckpt'
        source_fixture(self.text,source_path)
        g=contract.geometry(33,2,4,4)
        c=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],
            dataset_seal=seal['binding']['dataset_seal'],context_limit=8192)
        config=dict(contract=c,index_dir=str(index),data_dir=str(f.filtered),text_model_dir=str(self.text),
            output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2,
            test_source_checkpoint=str(source_path))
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
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((contract.ROOT/'run_samsone356m_nonloop_baseline_stage2_3090.sh').read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for value in ('physical32 logical32 new_params0','GBS128 micro4 GA4','microbatch_mean_CE','model--step-23086.ckpt'):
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
        for value in ('--nproc_per_node=8','samsone356m_nonloop_baseline_stage2.train','--cleanup','--token'):
            self.assertIn(value,calls)
