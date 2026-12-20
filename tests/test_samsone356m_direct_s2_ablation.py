"""Two isolated released-direct-S2 controls. Production encoder/weights are explicit tiny fixtures."""
import copy
import importlib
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
from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import LocalDDP,collective
from samsone356m_s2_training_fixture import training_fixture
from samsone_spri_nonloop_gradient_reference import batch
ROOT=Path(__file__).resolve().parents[1]
PACKAGES={'native':'samsone356m_nonloop_stage2_from_released','loop':'samsone356m_loop_l14_28x2_stage2_from_released'}

def configure(variant):
    global VARIANT,PACKAGE,contract,model,data,optimization,checkpoint,preflight,train,staging,smoke
    VARIANT=variant;PACKAGE=PACKAGES[variant]
    for name in ('contract','model','data','optimization','checkpoint','preflight','train','staging','smoke'):
        globals()[name]=importlib.import_module(PACKAGE+'.'+name)

def fixture(folder,rows=9):
    f=training_fixture(folder,rows);f.filtered=f.output;return f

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
    if VARIANT=='loop':importlib.import_module(PACKAGE+'.recurrent').install(native.text_model.model)
    return model.TrainingModel(native),instance,audit

def local_update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

class CommonTests:
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        configure(self.variant)
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-direct-'+self.variant+'-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)

    def test_complete_published_values_objects_and_fresh_four_groups(self):
        initialization=importlib.import_module(PACKAGE+'.initialization')
        path=self.folder/'released.ckpt';state=published_fixture(self.text,path)
        args=SimpleNamespace(checkpoint=path,text_model_dir=str(self.text))
        original={}
        def construct(*a,**kw):
            instance,audit=fixture_constructor(*a,**kw)
            original.update(dict(instance.model.named_parameters()))
            return instance,audit
        with patch.object(initialization,'construct',side_effect=construct),patch.object(contract,'PUBLISHED_SHA256',contract.identity(path)['sha256']),patch('torch.optim.AdamW',side_effect=AssertionError('no source optimizer')):
            wrapped,_,audit=model.build(args,torch.device('cpu'))
        self.assertEqual(set(state),set(wrapped.state_dict()))
        for name,value in state.items():self.assertTrue(torch.equal(value.float(),wrapped.state_dict()[name]),name)
        for name,p in original.items():self.assertIs(p,dict(wrapped.audio_lm.named_parameters())[name])
        self.assertEqual(audit['logical_layers'],len(contract.TRACE));self.assertEqual(audit['added_parameters'],0)
        for key in ('stage1_checkpoint_loaded','optimizer_created','scheduler_loaded','rng_loaded','data_cursor_loaded'):
            self.assertFalse(audit[key],key)
        opt=optimization.build_optimizer(wrapped,contract.geometry(272824))
        self.assertEqual(len(opt.param_groups),4);self.assertFalse(opt.state)
        self.assertTrue(all(g['lr']==1e-6 for g in opt.param_groups))
        self.assertFalse(any('router' in n or 'lora' in n for n in wrapped.state_dict()))

    def test_native_labels_causality_all32_gradients_and_no_extra_decoder_modules(self):
        wrapped,_,_=tiny_bundle(self.text);b=batch([10,20,30,0])
        self.assertEqual(model.source_probe(wrapped,b)['layer_trace'],list(contract.TRACE))
        wrapped(b).backward();grads=model.gradient_audit(wrapped,detailed=True)
        self.assertTrue(all(value>0 for value in grads['roles'].values()))
        self.assertTrue(all(p.grad is None for p in wrapped.parameters() if not p.requires_grad))
        native=wrapped.audio_lm
        self.assertIs(native.text_model.embedding_layer.weight,native.text_model.model.lm_head.weight)
        core=native.text_model.model.model
        core.routers=torch.nn.ModuleDict({'bad':torch.nn.Linear(16,5)})
        with self.assertRaisesRegex(ValueError,'extra decoder'):wrapped.audit()

    def test_production960_meta_inventory_zero_added_parameters(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        config=LlamaConfig.from_pretrained(contract.PACKAGE/'assets/smollm2-360m',local_files_only=True)
        config.vocab_size=34111
        with torch.device('meta'):lm=LlamaForCausalLM(config)
        original={n:(tuple(p.shape),p.numel()) for n,p in lm.model.named_parameters()}
        if self.variant=='loop':
            decoder=importlib.import_module(PACKAGE+'.recurrent').LoopDecoder(lm.model)
        else:decoder=lm.model
        self.assertEqual(original,{n:(tuple(p.shape),p.numel()) for n,p in decoder.named_parameters()})
        self.assertEqual((config.hidden_size,config.intermediate_size,config.num_attention_heads,config.num_key_value_heads),(960,2560,15,5))
        self.assertEqual(len({id(layer) for layer in decoder.layers}),32)
        self.assertEqual(contract.RECIPE['added_parameters'],0)
        self.assertEqual((contract.RECIPE['router_count'],contract.RECIPE['memory_slots']),(0,0))

    def test_all_update_lrs_wd_sampling_and_exact_s2_reader_match_mesh_direct(self):
        parent=importlib.import_module('samsone356m_mesh_l14_28x2_stage2_from_released.contract')
        pt=importlib.import_module('samsone356m_mesh_l14_28x2_stage2_from_released.train')
        pd=importlib.import_module('samsone356m_mesh_l14_28x2_stage2_from_released.data')
        g=contract.geometry(272824);self.assertEqual(g,parent.geometry(272824))
        for role in contract.PEAKS:
            self.assertEqual(contract.PEAKS[role],parent.PEAKS[role])
            self.assertEqual(contract.DECAYS[role],parent.DECAYS[role])
            for completed in range(g['total_steps']+1):self.assertEqual(contract.lr_at(completed,g,role),parent.lr_at(completed,g,role))
        for key in ('dtype','autocast','tf32','grad_scaler','dropout','gradient_clipping','use_cache','gradient_checkpointing','frozen','initial_lr','final_lr_fraction','warmup_ratio','schedule','loss','sequence','max_sequence_tokens','truncation','audio','sampling','staging'):
            self.assertEqual(contract.RECIPE[key],parent.RECIPE[key],key)
        for epoch in range(2):
            order=train.epoch_order(g['rows'],epoch);self.assertEqual(order,pt.epoch_order(g['rows'],epoch))
            for update in range(g['steps_per_epoch']):
                for rank in range(8):self.assertEqual(train.update_indices(order,update,rank,g),pt.update_indices(order,update,rank,g))
        for name in ('data.py','initialization.py','native_text.py','native_preprocessing.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(parent.PACKAGE/name).read_bytes(),name)
        f=fixture(self.folder,9)
        left=data.Records(data.build_index(f.output,self.text,self.folder/'new-cache'))
        right=pd.Records(pd.build_index(f.output,self.text,self.folder/'old-cache'))
        try:self.assertEqual([left[i] for i in range(9)],[right[i] for i in range(9)])
        finally:left.close();right.close()

    def test_cross_route_checkpoint_and_foreign_staging_roots_rejected(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100,1,1,2)
        opt=optimization.build_optimizer(wrapped,g)
        local_update(wrapped,[batch([10,20,0])],[True],opt);optimization.set_lrs(opt,1,g)
        c={'recipe':contract.RECIPE,'geometry':g}
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        other='loop' if self.variant=='native' else 'native'
        oc=importlib.import_module(PACKAGES[other]+'.contract')
        check=importlib.import_module(PACKAGES[other]+'.checkpoint')
        other_contract={'recipe':oc.RECIPE,'geometry':g}
        with self.assertRaises(ValueError):check.validate(saved,wrapped,opt,other_contract)
        for schema in (451,452,454,455,456,457,464,465,466,oc.SCHEMA):
            bad=copy.deepcopy(saved);bad['schema_version']=schema
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,c)
        restored,_,_=tiny_bundle(self.text);new=optimization.build_optimizer(restored,g)
        checkpoint.validate(saved,restored,new,c);restored.load_state_dict(saved['state_dict'],strict=True);new.load_state_dict(saved['optimizer'])
        self.assertTrue(torch.equal(restored(batch([10,20,0])),wrapped(batch([10,20,0]))))
        prefix='samsone356m_nonloop_direct_s2_' if self.variant=='native' else 'samsone356m_loop_direct_s2_'
        with patch.object(Path,'resolve',lambda p,*a,**kw:p),patch.object(Path,'is_symlink',return_value=False):
            good=Path('/dev/shm')/(prefix+'owner');self.assertEqual(staging.validate_root(good),good)
            for bad in ('samsone356m_mesh_direct_s2_owner',('samsone356m_loop_direct_s2_' if self.variant=='native' else 'samsone356m_nonloop_direct_s2_')+'owner'):
                with self.assertRaises(ValueError):staging.validate_root(Path('/dev/shm')/bad)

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
                       lambda x:x['scheduler']['next_lrs'].update(lm_decay=3.),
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
        path=self.folder/'config.json';path.write_text(json.dumps(dict(config,test_variant=self.variant)))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_direct_s2_ablation_cpu_worker.py'),str(path)]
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
        for value in (('physical32 logical32 slots0 routers0 params0' if self.variant=='native' else 'physical32 logical47 slots0 routers0 params0'),'GBS128 micro4 GA4','microbatch_mean_CE','samsone_356m_model_bf16.ckpt','projector3e-5 LM5e-5 four_named_groups no_extra_parameters','released_init skip_project_stage1'):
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


class NativeTests(CommonTests,unittest.TestCase):
    variant='native'

    def test_original_native32_forward_is_unchanged(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        native,_,_=parent_bundle(self.text,wrap=False)
        native.text_model.model.config.max_position_embeddings=8192
        native.float().eval()
        for module in native.modules():
            if isinstance(module,torch.nn.Dropout):module.p=0.
        b=batch([10,20,30,0]);decoder=native.text_model.model.model
        with torch.no_grad():expected,_=native(**b,max_tokens=None)
        wrapped=model.TrainingModel(native)
        self.assertIs(type(decoder),LlamaModel);self.assertIs(decoder,native.text_model.model.model)
        captured={}
        handle=native.text_model.model.register_forward_hook(lambda _m,_a,out:captured.update(logits=out.logits.detach().clone()))
        try:
            with torch.no_grad():actual=wrapped(b)
        finally:handle.remove()
        self.assertTrue(torch.equal(actual,expected.loss));self.assertTrue(torch.equal(captured['logits'],expected.logits))
        self.assertEqual(contract.TRACE,tuple(range(32)))
        with patch('transformers.__version__','4.57.6'):
            with self.assertRaisesRegex(ValueError,'transformers4.54.1'):wrapped.audit()


class LoopTests(CommonTests,unittest.TestCase):
    variant='loop'

    def test_parameter_objects_values_rng_and_reinstall_protection(self):
        recurrent=importlib.import_module(PACKAGE+'.recurrent')
        native,_,_=parent_bundle(self.text,wrap=False)
        original={n:v.clone() for n,v in native.state_dict().items()};objects=dict(native.named_parameters())
        rng=torch.get_rng_state().clone();decoder=recurrent.install(native.text_model.model)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(set(original),set(native.state_dict()))
        for n,v in original.items():self.assertTrue(torch.equal(v,native.state_dict()[n]),n)
        for n,p in objects.items():self.assertIs(p,dict(native.named_parameters())[n])
        self.assertEqual(len({id(layer) for layer in decoder.layers}),32)
        with self.assertRaises(ValueError):recurrent.install(native.text_model.model)

    def test_independent_two_pass_equations_gradients_boundaries_and_one_final_norm(self):
        from transformers.models.llama.modeling_llama import create_causal_mask
        for implementation in ('eager','sdpa'):
            wrapped,_,_=tiny_bundle(self.text);core=wrapped.audio_lm.text_model.model.model
            core.config._attn_implementation=implementation
            x=torch.randn(2,7,16,requires_grad=True);mask=torch.tensor([[1]*7,[1]*5+[0]*2])
            reference=copy.deepcopy(core);y=x.detach().clone().requires_grad_(True)
            inputs,outputs,norm_calls=[],[],[]
            handles=[core.layers[13].register_forward_pre_hook(lambda _m,a:inputs.append(a[0])),
                     core.layers[27].register_forward_hook(lambda _m,_a,out:outputs.append(out)),
                     core.norm.register_forward_hook(lambda *_:norm_calls.append(1))]
            try:actual=core(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
            finally:
                for h in handles:h.remove()
            self.assertEqual(len(inputs),2);self.assertEqual(len(outputs),2);self.assertEqual(norm_calls,[1])
            self.assertTrue(torch.equal(inputs[1],outputs[0]*mask[:,:,None]))
            self.assertTrue(inputs[1].requires_grad);outputs[0].retain_grad()
            pos=torch.arange(7);pid=pos[None]
            causal=create_causal_mask(config=reference.config,input_embeds=y,attention_mask=mask,
                cache_position=pos,past_key_values=None,position_ids=pid)
            rope=reference.rotary_emb(y,pid);h=y*mask[:,:,None]
            def blocks(value,indices):
                for index in indices:
                    value=reference.layers[index](value,attention_mask=causal,position_ids=pid,
                        past_key_value=None,cache_position=pos,position_embeddings=rope)*mask[:,:,None]
                return value
            pre=blocks(h,range(13));first=blocks(pre,range(13,28));second=blocks(first,range(13,28))
            expected=reference.norm(blocks(second,range(28,32)))*mask[:,:,None]
            torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)
            weights=torch.randn_like(actual)
            (actual*weights).sum().backward();(expected*weights).sum().backward()
            self.assertGreater(float(outputs[0].grad.abs().sum()),0.)
            torch.testing.assert_close(x.grad,y.grad,rtol=3e-4,atol=2e-6)
            for (n,p),(rn,rp) in zip(core.named_parameters(),reference.named_parameters()):
                self.assertEqual(n,rn)
                if p.requires_grad:
                    if p.grad is None:self.assertIsNone(rp.grad)
                    else:torch.testing.assert_close(p.grad,rp.grad,rtol=3e-4,atol=3e-6,msg=n)
            self.assertEqual(core.last_layer_trace,contract.TRACE);self.assertEqual(core.last_final_norm_calls,1)
            first_result=actual.detach().clone()
            again=core(inputs_embeds=x.detach(),attention_mask=mask,use_cache=False)
            self.assertIsNone(again.past_key_values);self.assertTrue(torch.equal(first_result,again.last_hidden_state))
            for kwargs in ({'use_cache':True},{'past_key_values':object()},{'cache_position':pos+1},{'attention_mask':None}):
                options=dict(inputs_embeds=x.detach(),attention_mask=mask,use_cache=False);options.update(kwargs)
                with self.assertRaises(ValueError):core(**options)
            core.gradient_checkpointing=True
            with self.assertRaises(ValueError):core(inputs_embeds=x.detach(),attention_mask=mask,use_cache=False)
