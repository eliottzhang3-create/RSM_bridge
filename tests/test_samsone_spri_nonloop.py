"""Native30 nonloop continuation: initialization, global objectives, DDP and two-epoch recovery."""
import copy
from contextlib import redirect_stdout
import io
import json
import math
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
common.offline(); common.vendor()
from samsone_spri_nonloop_baseline import contract, model, moe, optimization, checkpoint, data, initialization, preflight, staging, train
from test_samsone_s2_full_finetune import tiny_bundle as dense_bundle, tokenizer_files
from test_samsone_spri_stage1 import fixture, LocalDDP, collective

ROOT=Path(__file__).resolve().parents[1]


def source_bundle(text):
    _,instance,audit=dense_bundle(text)
    moe.replace_ffns(instance.model)
    return instance,audit


def tiny_bundle(text):
    instance,audit=source_bundle(text)
    return model.TrainingModel(instance.model),instance,audit


class Baseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='spri-nonloop-');self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)
        from transformers import LlamaConfig
        LlamaConfig(max_position_embeddings=2048).save_pretrained(self.text)

    def batch(self, post=(10,20,0)):
        from samsone_spri_nonloop_gradient_reference import batch
        return batch(list(post))

    def test_strict_source_restore_all_values_identity_no_svd_no_optimizer(self):
        from samsone_spri_stage1_eval import runtime as source_runtime
        from test_samsone_spri_stage1_eval import instance as parent_instance,actual_payload
        from test_samsone_s2_eval import instance_fixture
        from test_samsone_eval import MODEL
        initial=self.folder/'released.ckpt';initial.write_bytes(b'released constructor fixture')
        saved=actual_payload(parent_instance(),common.file_sha(initial))
        path=self.folder/'source11543.ckpt';torch.save(saved,path)
        args=SimpleNamespace(checkpoint=str(path),initial_checkpoint=str(initial))
        fresh=instance_fixture()
        with patch.object(source_runtime.native,'construct',return_value=(fresh,dict(MODEL,checkpoint_sha256=common.file_sha(initial)))),patch('torch.optim.AdamW',side_effect=AssertionError('new optimizer only after initialization')),patch('samsone_spri_stage1.moe.residual_weights',side_effect=AssertionError('no source SVD')),patch.object(moe,'residual_weights',side_effect=AssertionError('no baseline SVD')):
            obj,audit=initialization._native(args)
        self.assertEqual(audit['nonloop_source_identity']['max_logit_error'],0.)
        self.assertEqual(audit['nonloop_source_identity']['new_parameters'],0)
        self.assertTrue(all(torch.equal(v,saved['state_dict']['audio_lm.'+n]) for n,v in obj.model.state_dict().items()))
        wrapped=model.TrainingModel(obj.model)
        self.assertFalse(optimization.build_optimizer(wrapped,contract.geometry(100)).state)
        self.assertEqual(len(wrapped.audio_lm.text_model.model.model.layers),30)
        self.assertFalse(any('loop_adapters' in n or 'loop_step' in n for n in wrapped.state_dict()))

    def test_mean20_native_trace_padding_dummy_and_branch_independent_reference(self):
        wrapped,obj,_=tiny_bundle(self.text);wrapped.diagnostics=True
        retained=[];trace=[];inputs=[];lm=obj.model.text_model.model
        handles=[lm.model.norm.register_forward_pre_hook(lambda m,a:retained.extend(x.last for x in wrapped.moes)),
                 wrapped.moes[0].register_forward_pre_hook(lambda m,a:inputs.append(a[0].detach().clone()))]
        handles.extend(layer.register_forward_pre_hook(lambda m,a,i=i:trace.append(i)) for i,layer in enumerate(lm.model.layers))
        try:parts=wrapped(self.batch())
        finally:
            for h in handles:h.remove()
        self.assertEqual(trace,list(range(30)));self.assertEqual(len(retained),20)
        torch.testing.assert_close(parts['lb'],sum(x['lb'] for x in retained)/20)
        torch.testing.assert_close(parts['z'],sum(x['z'] for x in retained)/20)
        self.assertEqual(tuple(parts['counts'].shape),(20,4))
        with torch.no_grad():
            block=wrapped.moes[0];x=inputs[0].reshape(-1,16)
            z=torch.nn.functional.linear(x,block.router.weight);top=z.topk(2,dim=-1).indices
            weights=z.gather(1,top).softmax(-1)
            all_weights=torch.zeros_like(z).scatter(1,top,weights)
            def explicit_mlp(expert):
                return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(x,expert.gate_proj.weight))*torch.nn.functional.linear(x,expert.up_proj.weight),expert.down_proj.weight)
            routed=sum(explicit_mlp(e)*all_weights[:,i,None] for i,e in enumerate(block.experts))
            shared=explicit_mlp(block.shared_experts)
            expected=torch.stack((routed.double().square().sum(),shared.double().square().sum()))
        torch.testing.assert_close(parts['branch_squares'][0],expected,rtol=1e-5,atol=1e-10)
        (parts['ce_sum']/parts['answer_tokens']+.01*parts['lb']+.0001*parts['z']).backward()
        model.gradient_audit(wrapped,detailed=True)
        before={n:p.detach().clone() for n,p in wrapped.named_parameters() if p.requires_grad and model.parameter_role(n,p)=='routed_gate_up'}
        opt=optimization.build_optimizer(wrapped,contract.geometry(100));opt.step()
        self.assertTrue(any(not torch.equal(p,before[n]) for n,p in wrapped.named_parameters() if n in before))
        self.assertTrue(all(p in opt.state for p in wrapped.parameters() if p.requires_grad))
        wrapped.zero_grad(set_to_none=True)
        dummy=wrapped(self.batch(),is_real=False)
        self.assertEqual(int(dummy['tokens'].sum()),0)
        (dummy['ce_sum']+.01*dummy['lb']+.0001*dummy['z']).backward()
        self.assertTrue(all(p.grad is not None and not bool(p.grad.any()) for p in wrapped.parameters() if p.requires_grad))
        padded=self.batch()
        for key in ('input_ids','attention_mask'):
            padded['post_audio_tokens_batch'][key]=torch.nn.functional.pad(padded['post_audio_tokens_batch'][key],(0,3))
        padded['response_mask_batch']=torch.nn.functional.pad(padded['response_mask_batch'],(0,3))
        wrapped.eval()
        with torch.no_grad():a=wrapped(self.batch());b=wrapped(padded)
        torch.testing.assert_close(a['ce_sum'],b['ce_sum'],rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(a['counts'],b['counts'],rtol=0,atol=0)

    def test_data_schedule_and_initial_weights_match_loop_control(self):
        from samsone_spri_loop_5_20x2_5 import contract as loop_contract,train as loop_train
        from test_samsone_spri_loop import tiny_bundle as loop_bundle
        g=contract.geometry(1477384);self.assertEqual(g,loop_contract.geometry(1477384))
        for key in ('dtype','adamw','frozen','warmup_ratio','initial_lr','final_lr_fraction'):
            if key!='adamw':self.assertEqual(contract.RECIPE[key],loop_contract.RECIPE[key])
        self.assertEqual(contract.RECIPE['adamw']['betas'],loop_contract.RECIPE['adamw']['betas'])
        for role in contract.PEAKS:
            self.assertEqual(contract.DECAYS[role],loop_contract.DECAYS[role])
            for step in (0,1,1154,11543,23085):self.assertEqual(contract.lr_at(step,g,role),loop_contract.lr_at(step,g,role))
        for epoch in range(2):self.assertEqual(train.epoch_order(129,epoch),loop_train.epoch_order(129,epoch))
        single=tiny_bundle(self.text)[0];loop=loop_bundle(self.text)[0]
        for n,p in single.state_dict().items():self.assertTrue(torch.equal(p,loop.state_dict()[n]),n)

    def test_production576_1536_meta_inventory_no_new_parameters(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(hidden_size=576,intermediate_size=1536,num_hidden_layers=30,vocab_size=34111,num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True)
        with torch.device('meta'):
            lm=LlamaForCausalLM(cfg);audio=SimpleNamespace(text_model=SimpleNamespace(model=lm))
            dense=sum(p.numel() for p in lm.parameters());moe.replace_ffns(audio,initialize=False)
        self.assertEqual(len(lm.model.layers),30)
        self.assertEqual(sum(p.numel() for p in lm.parameters())-dense,20*(4*3*576*1536+4*576))
        self.assertFalse(hasattr(lm.model,'loop_adapters'))




    def test_global_token_ce_and_diagnostic_gradient_against_direct_objective(self):
        wrapped,_,_=tiny_bundle(self.text);reference=tiny_bundle(self.text)[0]
        batches=[self.batch(),self.batch((10,20,30,40,0))]
        outputs=[reference(b) for b in batches]
        ce=sum(x['ce_sum'] for x in outputs)/sum(x['answer_tokens'] for x in outputs)
        aux=sum(.01*x['lb']+.0001*x['z'] for x in outputs)/2
        (ce+aux).backward();g=contract.geometry(1000)
        expected=optimization.build_optimizer(reference,g);torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.);expected.step()
        opt=optimization.build_optimizer(wrapped,g)
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'get_rank',return_value=0),patch.object(optimization.dist,'all_reduce'):
            values,audit=optimization.optimizer_update(LocalDDP(wrapped),batches,[True,True],opt,torch.device('cpu'),g,0,collective,diagnose=True,detailed=True)
        self.assertAlmostEqual(values['ce'],float(ce),places=5)
        self.assertAlmostEqual(values['loss'],values['ce']+.01*values['lb_mean20']+.0001*values['z_mean20'],places=10)
        for n,p in wrapped.named_parameters():torch.testing.assert_close(p,dict(reference.named_parameters())[n],rtol=2e-5,atol=2e-7,msg=n)
        self.assertTrue(values['branch_diagnostics']);self.assertIsNotNone(audit['gradient_ratio'])
        self.assertLessEqual(audit['after_clip_l2'],1.00001)

    def test_production_schedule_two_epochs_tail_and_unique_parameter_inventory(self):
        g=contract.geometry(1477384)
        self.assertEqual((g['steps_per_epoch'],g['total_steps'],g['warmup_steps'],g['last_update_rows']),(11543,23086,1155,8))
        for role,peak in contract.PEAKS.items():
            self.assertEqual(contract.lr_at(0,g,role),1e-6)
            self.assertAlmostEqual(contract.lr_at(1154,g,role),peak)
            self.assertAlmostEqual(contract.lr_at(23085,g,role),.1*peak)
            self.assertGreater(contract.lr_at(11543,g,role),.1*peak)
        wrapped,_,_=tiny_bundle(self.text);opt=optimization.build_optimizer(wrapped,g)
        params=[id(p) for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(params),len(set(params)));self.assertEqual(len(opt.param_groups),5)
        self.assertTrue(all(p.requires_grad for group in opt.param_groups for p in group['params']))
        for epoch in range(2):
            order=train.epoch_order(1477384,epoch)
            tail=[i for rank in range(8) for ids in train.update_indices(order,11542,rank,g) for i in ids]
            self.assertEqual(len(tail),8);self.assertEqual(set(tail),set(order[-8:]))

    def launch(self,value,stop=None,mode=None):
        path=self.folder/'worker-config.json';path.write_text(json.dumps(value))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env={**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1','MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        processes=[];streams=[]
        try:
            for rank in range(2):
                log=self.folder/f'worker-{time.time_ns()}-{rank}.log';stream=log.open('wb');streams.append((stream,log))
                command=[sys.executable,'-B',str(ROOT/'tests/samsone_spri_nonloop_cpu_worker.py'),str(path)]
                if mode:command.append(mode)
                elif stop is not None:command.append(str(stop))
                processes.append(subprocess.Popen(command,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},stdout=stream,stderr=subprocess.STDOUT))
            for process,(_,log) in zip(processes,streams):
                self.assertEqual(process.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-22000:])
        finally:
            for process in processes:
                if process.poll() is None:process.kill()
                process.wait()
            for stream,_ in streams:stream.close()

    def test_forced_sparse_two_rank_ga_empty_rank_global_gradient(self):
        output=self.folder/'reference.json'
        self.launch(dict(text_model_dir=str(self.text),reference_output=str(output)),mode='reference')
        report=json.loads(output.read_text());self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['checks'][-1]['microbatches'],1)

    def test_two_epoch_ddp_tail_and_epoch_boundary_full_state_resume(self):
        f=fixture(self.folder,9);index=data.build_index(f.filtered,self.text,self.folder/'cache');seal=data.verify_index(index)
        g=contract.geometry(9,2,1,2)
        c=dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'],context_limit=seal['binding']['context_limit'])
        config=dict(contract=c,index_dir=str(index),data_dir=str(f.filtered),text_model_dir=str(self.text),output_root=str(self.folder/'full'),resume_checkpoint=None,resume_step=0,loader_workers=2,stage_workers=2)
        self.launch(config)
        resumed=dict(config,output_root=str(self.folder/'resumed'));self.launch(resumed,g['steps_per_epoch'])
        saved=Path(resumed['output_root'])/f"formal/checkpoints/model--step-{g['steps_per_epoch']}.ckpt"
        resumed.update(resume_checkpoint=str(saved),resume_step=g['steps_per_epoch']);self.launch(resumed)
        final=[]
        for value in (config,resumed):
            run=Path(value['output_root'])/'formal';report=json.loads((run/'training_report.json').read_text())
            self.assertEqual(report['total_training_rows'],18);self.assertTrue(report['complete_all_epochs_coverage'])
            final.append(torch.load(run/f"checkpoints/model--step-{g['total_steps']}.ckpt",weights_only=True))
        for n,p in final[0]['state_dict'].items():torch.testing.assert_close(p,final[1]['state_dict'][n],rtol=1e-5,atol=1e-8,msg=n)
        for key,state in final[0]['optimizer']['state'].items():
            for n,p in state.items():torch.testing.assert_close(p,final[1]['optimizer']['state'][key][n],rtol=1e-5,atol=1e-8)
        metrics=[json.loads(x) for x in (Path(config['output_root'])/'formal/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([m['effective_global_batch'] for m in metrics],[4,4,1]*2)
        self.assertEqual(len(metrics[-1]['routing_counts']),20)

    def test_initialization_artifact_exact_parent_preserved_and_cpu_preflight_no_audio(self):
        source=self.folder/'source11543.ckpt';source.write_bytes(b'fixture source checkpoint')
        released=self.folder/'released.ckpt';released.write_bytes(b'fixture released checkpoint')
        f=fixture(self.folder,9)
        args=SimpleNamespace(checkpoint=source,initial_checkpoint=released,text_model_dir=str(self.text),
            whisper_dir=str(common.WHISPER_CONFIG_DIR),data_dir=f.filtered,output_root=self.folder/'out',
            index_cache_root=self.folder/'cache',initialization_cache_root=self.folder/'init',
            config_output=self.folder/'admission.json',resume_checkpoint=None,stage_workers=2,loader_workers=2,job_memory_gib=256)
        def constructor(_):
            obj,audit=source_bundle(self.text)
            return obj,dict(audit,checkpoint_sha256=contract.identity(source)['sha256'])
        views=json.loads((f.filtered/'dataset_report.json').read_text())['retained_view_counts']
        with patch.object(initialization,'_native',side_effect=constructor),patch.object(preflight,'EXPECTED_ROWS',9),patch.object(preflight,'EXPECTED_VIEWS',views),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no preflight audio')):
            value=preflight.prepare(args)
            seal=initialization.verify_artifact(value['moe_initialization'])
            self.assertEqual(seal['conversion']['new_parameters'],0)
            self.assertFalse(seal['conversion']['svd_executed'])
            wrapped,_,_=initialization.load_model(SimpleNamespace(**value),torch.device('cpu'))
            original,_=source_bundle(self.text)
            for n,p in original.model.state_dict().items():
                self.assertTrue(torch.equal(p,wrapped.state_dict()['audio_lm.'+n]),n)
            with patch.object(initialization,'_native',side_effect=AssertionError('cache should reuse')):
                _,path=initialization.ensure_artifact(args,args.initialization_cache_root)
                self.assertEqual(str(path),value['moe_initialization'])
        self.assertEqual(value['contract']['geometry']['epochs'],2)
        with patch.object(initialization,'ensure_artifact',side_effect=AssertionError('counts first')):
            with self.assertRaisesRegex(ValueError,'1477384'):preflight.prepare(args)


    def test_checkpoint_rejects_old_schema_corrupt_inventory_and_scheduler(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100)
        opt=optimization.build_optimizer(wrapped,g)
        parts=wrapped(self.batch());(parts['ce_sum']/parts['answer_tokens']+.01*parts['lb']+.0001*parts['z']).backward();opt.step();optimization.set_lrs(opt,1,g)
        c=dict(recipe=contract.RECIPE,geometry=g)
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))]*8,model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,c),1)
        for change in ('schema','loop_schema','inventory','schedule','moment'):
            altered=copy.deepcopy(saved)
            if change=='schema':altered['schema_version']=42
            if change=='loop_schema':altered['schema_version']=431
            if change=='inventory':altered['optimizer_inventory'].reverse()
            if change=='schedule':altered['scheduler']['next_lrs']['router']=0.
            if change=='moment':next(iter(altered['optimizer']['state'].values()))['step'].zero_()
            with self.assertRaises(ValueError):checkpoint.validate(altered,wrapped,opt,c)

    def test_bash_launcher_cpu_failure_preflight_only_and_one_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=ROOT/'code/RSmol/run_samsone_spri_nonloop_baseline_3090.sh'
        preview=subprocess.run([bash,str(wrapper),'--check-args'],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        self.assertIn('updates23086 warmup1155',preview.stdout);self.assertNotIn('adapter5e-5',preview.stdout)
        conda=self.folder/'conda/etc/profile.d/conda.sh';conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n',newline='\n')
        bins=self.folder/'bin';bins.mkdir()
        (bins/'python').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$CPU_CAPTURE"\nexit "${FAIL_CPU:-0}"\n',newline='\n')
        (bins/'vc').write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n',newline='\n')
        for p in bins.iterdir():p.chmod(0o755)
        cpu=self.folder/'cpu';vc=self.folder/'vc'
        env={**os.environ,'RSMOL_CONDA_BASE':conda.parents[2].as_posix(),'CPU_CAPTURE':cpu.as_posix(),'VC_CAPTURE':vc.as_posix()}
        def call(extra=(),fail='0'):
            return subprocess.run([bash,'-c','bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"','test',bins.as_posix(),wrapper.as_posix(),'--output-dir',str(self.folder/'output with spaces'),*extra],env={**env,'FAIL_CPU':fail},capture_output=True,text=True)
        self.assertEqual(call(('--preflight-only',)).returncode,0);self.assertFalse(vc.exists())
        result=call();self.assertEqual(result.returncode,0,result.stderr)
        values=vc.read_text().splitlines();self.assertEqual(values.count('submit'),1)
        self.assertEqual(values[values.index('-g')+1],'8');self.assertEqual(values[values.index('-m')+1],'256G')
        self.assertIn('samsone_spri_nonloop_baseline.preflight',cpu.read_text())
        before=vc.read_bytes();self.assertNotEqual(call(fail='7').returncode,0);self.assertEqual(vc.read_bytes(),before)


    def test_longest_row_smoke_restores_weights_rng_and_formal_optimizer(self):
        from samsone_spri_nonloop_baseline.smoke import node_smoke
        f=fixture(self.folder,9);index=data.build_index(f.filtered,self.text,self.folder/'cache')
        wrapped,instance,_=tiny_bundle(self.text);records=data.Records(index);self.addCleanup(records.close)
        dataset=data.AudioDataset(records,instance);g=contract.geometry(9,1,1,2)
        before={n:v.clone() for n,v in wrapped.state_dict().items()};rng=checkpoint.rng_state(torch.device('cpu'))
        formal=optimization.build_optimizer(wrapped,g)
        with patch.object(optimization.dist,'get_world_size',return_value=1),patch.object(optimization.dist,'get_rank',return_value=0),patch.object(optimization.dist,'all_reduce'),patch('torch.distributed.all_reduce'):
            result=node_smoke(LocalDDP(wrapped),dataset,self.tokenizer,g,torch.device('cpu'),collective)
        self.assertTrue(all(torch.equal(v,before[n]) for n,v in wrapped.state_dict().items()))
        self.assertTrue(torch.equal(torch.get_rng_state(),rng['torch']));self.assertFalse(formal.state)
        self.assertEqual(result['formal_updates_consumed'],0)
        self.assertEqual(set(result['phases']),{'first','allocated_moments'})

    def test_staging_raw_bytes_once_and_owned_cleanup_without_audio_decode(self):
        f=fixture(self.folder,9);index=data.build_index(f.filtered,self.text,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close);root=self.folder/'owned-stage'
        with patch.object(staging,'validate_root',side_effect=lambda x:Path(x)),patch.object(staging,'remaining_memory',return_value=None),patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)),patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('staging cannot decode')):
            producer=staging.Stager(records,root,'token',2)
            try:
                producer.thread.join();self.assertIsNone(producer.error);self.assertTrue(producer.complete)
                self.assertEqual(producer.copied,len(producer.entries))
                for path in producer.entries:
                    self.assertEqual(Path(path).read_bytes(),(root/staging.local_name(path)).read_bytes())
                with self.assertRaisesRegex(ValueError,'ownership'):staging.cleanup(root,'wrong')
            finally:producer.close()
            staging.cleanup(root,'token');self.assertFalse(root.exists())

    def test_full_cot_beyond500_tokens_preserved_with_native_answer_labels(self):
        f=fixture(self.folder,9,full_answer='the train is moving along the railway. '*100)
        index=data.build_index(f.filtered,self.text,self.folder/'cache');records=data.Records(index);self.addCleanup(records.close)
        wrapped,instance,_=tiny_bundle(self.text)
        chosen=next(i for i in range(len(records)) if records[i]['view']=='audiomcq_cot')
        item=records[chosen];self.assertGreater(52+len(item['post']),500);self.assertEqual(item['post'][-1],0)
        dataset=data.AudioDataset(records,instance);batch=data.collate([dataset[chosen]],self.tokenizer)
        wrapped.eval()
        with torch.no_grad():parts=wrapped(batch)
        self.assertEqual(int(parts['answer_tokens']),sum(item['response']))
        self.assertTrue(torch.isfinite(parts['ce_sum']));self.assertEqual(int(parts['tokens'][0]),52+len(item['post']))


if __name__=='__main__':unittest.main()
