"""Original native32 baseline, matched MeSH controls, full data and DDP recovery."""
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
from samsone356m_nonloop_baseline import contract,model,data,optimization,checkpoint,preflight,train,staging,smoke
from test_samsone356m_s2_full_finetune import tiny_bundle as parent_bundle,tokenizer_files
from test_samsone_spri_stage1 import fixture,LocalDDP,collective
from samsone_spri_nonloop_gradient_reference import batch
ROOT=Path(__file__).resolve().parents[1]

def tiny_bundle(text):
    native,instance,audit=parent_bundle(text,wrap=False)
    native.text_model.model.config.max_position_embeddings=8192
    return model.TrainingModel(native),instance,audit

def local_update(wrapped,batches,flags,opt):
    with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'all_reduce',lambda x,**kw:None):
        return optimization.optimizer_update(LocalDDP(wrapped),batches,flags,opt,torch.device('cpu'),collective=collective,detailed=True)

class Tests(unittest.TestCase):
    def test_original_native32_objects_weights_and_direct_forward_are_unchanged(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        native,instance,_=parent_bundle(self.text,wrap=False)
        native.float().eval()
        # Matched training dropout policy is the only runtime setting adjustment.
        for m in native.modules():
            if isinstance(m,torch.nn.Dropout):m.p=0.
        before={n:p.clone() for n,p in native.state_dict().items()}
        objects=dict(native.named_parameters());decoder=native.text_model.model.model
        b=batch([10,20,30,0])
        with torch.no_grad():expected,_=native(**b,max_tokens=None)
        wrapped=model.TrainingModel(native)
        self.assertIs(native.text_model.model.model,decoder)
        self.assertIs(type(decoder),LlamaModel)
        self.assertEqual(set(before),set(native.state_dict()))
        self.assertTrue(all(torch.equal(v,native.state_dict()[n]) for n,v in before.items()))
        for n,p in objects.items():self.assertIs(p,dict(native.named_parameters())[n])
        captured={}
        def save(_m,_args,out):captured['logits']=out.logits.detach().clone()
        handle=native.text_model.model.register_forward_hook(save)
        try:
            with torch.no_grad():actual=wrapped(b)
        finally:handle.remove()
        self.assertTrue(torch.equal(actual,expected.loss))
        self.assertTrue(torch.equal(captured['logits'],expected.logits))
        self.assertIs(native.text_model.embedding_layer.weight,native.text_model.model.lm_head.weight)

    def test_native_labels_causality_all32_task_gradients_and_freeze_policy(self):
        wrapped,_,_=tiny_bundle(self.text);b=batch([10,20,30,0])
        report=model.source_probe(wrapped,b)
        self.assertEqual(report['layer_trace'],list(range(32)))
        initial=model.frozen_digest(wrapped)
        opt=optimization.build_optimizer(wrapped,contract.geometry(128))
        _,grad=local_update(wrapped,[b],[True],opt)
        self.assertTrue(all(v>0 for v in grad['roles'].values()))
        self.assertEqual(initial,model.frozen_digest(wrapped))
        self.assertTrue(all(p.grad is None for p in wrapped.parameters() if not p.requires_grad))
        self.assertFalse(any('router' in n or 'lora' in n or 'reentry' in n for n in wrapped.state_dict()))
        self.assertFalse(wrapped.audio_lm.text_model.model.config.use_cache)

    def test_common_initial_weights_all_update_lrs_wd_and_exact_sampling_match_mesh(self):
        from samsone356m_mesh_l14_28x2 import contract as mesh_contract,optimization as mesh_opt,train as mesh_train
        from test_samsone356m_mesh import tiny_bundle as mesh_bundle
        baseline,_,_=tiny_bundle(self.text);mesh,_,_=mesh_bundle(self.text)
        original=baseline.state_dict();other=mesh.state_dict()
        self.assertTrue(set(original)<set(other))
        self.assertTrue(all(torch.equal(p,other[n]) for n,p in original.items()))
        extra={n:p for n,p in other.items() if n not in original}
        self.assertEqual(len(extra),12)
        self.assertTrue(all('.routers.' in n for n in extra))
        g=contract.geometry(1477384)
        self.assertEqual(g,mesh_contract.geometry(1477384))
        for role in contract.PEAKS:
            self.assertEqual(contract.DECAYS[role],mesh_contract.DECAYS[role])
            for completed in range(g['total_steps']):
                self.assertEqual(contract.lr_at(completed,g,role),mesh_contract.lr_at(completed,g,role))
        a=optimization.build_optimizer(baseline,g);b=mesh_opt.build_optimizer(mesh,g)
        def roles(instance,optimizer):
            names={id(p):n for n,p in instance.named_parameters()}
            return {names[id(p)]:(group['role'],group['weight_decay']) for group in optimizer.param_groups for p in group['params']}
        ar,br=roles(baseline,a),roles(mesh,b)
        self.assertEqual(ar,{n:br[n] for n in ar})
        for epoch in range(2):
            order=train.epoch_order(1477384,epoch)
            self.assertEqual(order,mesh_train.epoch_order(1477384,epoch))
            for update in (0,1,g['steps_per_epoch']-1):
                for rank in range(8):
                    self.assertEqual(train.update_indices(order,update,rank,g),mesh_train.update_indices(order,update,rank,g))
            tail=[i for rank in range(8) for ids in train.update_indices(order,g['steps_per_epoch']-1,rank,g) for i in ids]
            self.assertEqual(len(tail),8);self.assertEqual(set(tail),set(order[-8:]))

    def test_production_meta_native32_has_no_added_parameters_and_expected_dimensions(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        from transformers.models.llama.modeling_llama import LlamaModel
        config=LlamaConfig.from_pretrained(contract.PACKAGE/'assets/smollm2-360m',local_files_only=True)
        config.vocab_size=34111
        with torch.device('meta'):lm=LlamaForCausalLM(config)
        self.assertIs(type(lm.model),LlamaModel)
        self.assertEqual(len(lm.model.layers),32)
        self.assertEqual((config.hidden_size,config.intermediate_size,config.num_attention_heads,config.num_key_value_heads),(960,2560,15,5))
        for layer in lm.model.layers:
            self.assertEqual(tuple(layer.mlp.gate_proj.weight.shape),(2560,960))
        self.assertEqual(contract.RECIPE['added_parameters'],0)
        self.assertEqual(contract.TRACE,tuple(range(32)))

    def test_v4_text_ids_masks_views_and_order_match_mesh_exactly(self):
        from samsone356m_mesh_l14_28x2 import data as mesh_data
        f=fixture(self.folder,9,full_answer='because the train is passing. '*180)
        with patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('admission must not decode audio')):
            ia=data.build_index(f.filtered,self.text,self.folder/'base-cache')
            ib=mesh_data.build_index(f.filtered,self.text,self.folder/'mesh-cache')
        a,b=data.Records(ia),mesh_data.Records(ib)
        self.addCleanup(a.close);self.addCleanup(b.close)
        self.assertEqual(len(a),len(b))
        for i in range(len(a)):self.assertEqual(a[i],b[i])
        for field in ('rows','max_sequence_tokens','source_counts','view_counts','longest_row','probe_rows'):
            self.assertEqual(a.seal[field],b.seal[field])
        self.assertGreater(a.seal['max_sequence_tokens'],500)

    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='s356-nonloop-');self.addCleanup(self.tmp.cleanup)
        self.folder=Path(self.tmp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)

    def test_microbatch_mean_objective_and_two_curves_not_global_token_ce(self):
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
        prod=contract.geometry(1477384)
        self.assertEqual((prod['total_steps'],prod['warmup_steps'],prod['last_update_rows']),(23086,1155,8))
        for role,peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0,prod,role),1e-6)
            self.assertEqual(contract.lr_at(1154,prod,role),peak)
            self.assertAlmostEqual(contract.lr_at(23085,prod,role),peak*.1,places=14)
        ids=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertEqual(len(opt.param_groups),4)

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

    def test_published_model_only_strict_restore_native_unchanged_and_wrong_source_rejection(self):
        from samsone_stage1.runtime import load_checkpoint
        import samsone356m_nonloop_baseline.initialization as init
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
        path=self.folder/'config.json';path.write_text(json.dumps(config))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
            'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone356m_nonloop_cpu_worker.py'),str(path)]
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
        wrapper=self.folder/'entry.sh';wrapper.write_bytes((contract.ROOT/'run_samsone356m_nonloop_baseline_3090.sh').read_bytes())
        result=subprocess.run([bash,str(wrapper),'--check-args'],text=True,capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr)
        for value in ('native_singlepass physical32 logical32 new_params0','GBS128 micro4 GA4','microbatch_mean_CE','samsone_356m_model_bf16.ckpt'):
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
        for value in ('--nproc_per_node=8','samsone356m_nonloop_baseline.train','--cleanup','--token'):
            self.assertIn(value,calls)

