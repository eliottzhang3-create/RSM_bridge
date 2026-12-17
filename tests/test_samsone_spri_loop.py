"""Native30 shared loops: independent forward/loss/gradient, DDP and resume checks."""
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
from samsone_spri_loop_5_20x2_5 import contract, recurrent, model, moe, optimization, checkpoint, data, initialization, preflight, staging, train
from test_samsone_s2_full_finetune import tiny_bundle as dense_bundle, tokenizer_files
from test_samsone_spri_stage1 import fixture, LocalDDP, collective

ROOT=Path(__file__).resolve().parents[1]


def source_bundle(text):
    _,instance,audit=dense_bundle(text)
    moe.replace_ffns(instance.model)
    return instance,audit


def tiny_bundle(text):
    instance,audit=source_bundle(text)
    recurrent.install(instance.model)
    return model.TrainingModel(instance.model),instance,audit


class Loops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='spri-loop-');self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name);self.text=self.folder/'text';self.tokenizer=tokenizer_files(self.text)
        from transformers import LlamaConfig
        LlamaConfig(max_position_embeddings=2048).save_pretrained(self.text)

    def batch(self, post=(10,20,0)):
        from samsone_spri_loop_gradient_reference import batch
        return batch(list(post))

    def test_gate_zero_identity_norm_copy_and_independent_second_pass_reference(self):
        instance,_=source_bundle(self.text);lm=instance.model.text_model.model;lm.eval()
        x=torch.randn(1,7,16);mask=torch.ones(1,7,dtype=torch.long)
        with torch.no_grad():
            for layer in lm.model.layers[5:25]:layer.mlp.valid_mask=mask.bool()
            before=lm(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
        decoder=recurrent.install(instance.model);wrapped=model.TrainingModel(instance.model);wrapped.eval()
        decoder.gate_override=0.
        with torch.no_grad():
            bypass=lm(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
        torch.testing.assert_close(before,bypass,rtol=0,atol=0)
        self.assertEqual(decoder.last_trace,contract.TRACE)
        for index,adapter in enumerate(decoder.loop_adapters):
            self.assertTrue(torch.equal(adapter.attn_norm.weight,decoder.layers[index+5].input_layernorm.weight))
            self.assertIsNot(adapter.attn_norm.weight,decoder.layers[index+5].input_layernorm.weight)
            self.assertEqual(float(adapter.attn_gate.weight.abs().sum()),0.)
            self.assertAlmostEqual(float(adapter.attn_gate.bias),-3.)
        decoder.gate_override=None
        with torch.no_grad():
            actual=lm(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
            h=x; rope=decoder.rotary_emb(h,torch.arange(7)[None]); attention=recurrent.causal_mask(mask.bool(),0,7,h.dtype)
            for logical,physical in enumerate(contract.TRACE):
                layer=decoder.layers[physical]
                args=dict(attention_mask=attention,position_ids=torch.arange(7)[None],past_key_value=None,
                          use_cache=False,cache_position=torch.arange(7),position_embeddings=rope)
                if 5<=physical<25:layer.mlp.valid_mask=mask.bool()
                if logical==25:h=h+decoder.loop_step_emb
                if 25<=logical<45:
                    ad=decoder.loop_adapters[physical-5]
                    u=torch.nn.functional.rms_norm(h,ad.attn_norm.weight.shape,ad.attn_norm.weight,ad.attn_norm.variance_epsilon)
                    a=layer.self_attn(hidden_states=u,**args)[0]
                    h=h+torch.sigmoid(torch.nn.functional.linear(u,ad.attn_gate.weight,ad.attn_gate.bias))*a
                    v=torch.nn.functional.rms_norm(h,ad.moe_norm.weight.shape,ad.moe_norm.weight,ad.moe_norm.variance_epsilon)
                    m=layer.mlp(v)
                    h=h+torch.sigmoid(torch.nn.functional.linear(v,ad.moe_gate.weight,ad.moe_gate.bias))*m
                else:h=layer(h,**args)
            expected=lm.lm_head(decoder.norm(h))
        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7)
        decoder.clear_records()

    def test_cached_six_increments_chunked_full_and_causality(self):
        wrapped,instance,_=tiny_bundle(self.text);wrapped.eval();lm=instance.model.text_model.model
        for backend in ('eager','sdpa'):
            lm.set_attn_implementation(backend)
            whole=torch.randn(1,6,16);past=None
            with torch.no_grad():
                for step in range(6):
                    query=whole if step==0 else nextx
                    out=lm(inputs_embeds=query,attention_mask=torch.ones(1,whole.shape[1],dtype=torch.long),past_key_values=past,use_cache=True)
                    past=out.past_key_values
                    full=lm(inputs_embeds=whole,attention_mask=torch.ones(1,whole.shape[1],dtype=torch.long),use_cache=False)
                    torch.testing.assert_close(out.logits[:,-1],full.logits[:,-1],rtol=1e-4,atol=1e-4)
                    self.assertEqual(len(past),50)
                    self.assertEqual([past.get_seq_length(i) for i in range(50)],[whole.shape[1]]*50)
                    self.assertEqual(len({past[i][0].data_ptr() for i in range(50)}),50)
                    nextx=lm.get_input_embeddings()(full.logits[:,-1].argmax(-1)[:,None]);whole=torch.cat((whole,nextx),1)
                chunk=torch.randn(1,2,16);fullx=torch.cat((whole[:,:-1],chunk),1)
                got=lm(inputs_embeds=chunk,attention_mask=torch.ones(1,fullx.shape[1],dtype=torch.long),past_key_values=past,use_cache=True)
                ref=lm(inputs_embeds=fullx,attention_mask=torch.ones(1,fullx.shape[1],dtype=torch.long),use_cache=False)
                torch.testing.assert_close(got.logits,ref.logits[:,-2:],rtol=1e-4,atol=1e-4)
                altered=fullx.clone();altered[:,5:]=0
                fut=lm(inputs_embeds=altered,attention_mask=torch.ones(1,fullx.shape[1],dtype=torch.long),use_cache=False)
                torch.testing.assert_close(ref.logits[:,:5],fut.logits[:,:5],rtol=1e-4,atol=1e-4)
        lm.model.clear_records()

    def test_mean40_loss_padding_dummy_labels_and_all_parameter_gradients(self):
        wrapped,instance,_=tiny_bundle(self.text)
        batch=self.batch();wrapped.diagnostics=True
        retained=[]
        h=instance.model.text_model.model.model.norm.register_forward_pre_hook(lambda m,a:retained.extend(instance.model.text_model.model.model.records))
        try:parts=wrapped(batch)
        finally:h.remove()
        self.assertEqual(len(retained),40)
        torch.testing.assert_close(parts['lb'],sum(x['lb'] for x in retained)/40)
        torch.testing.assert_close(parts['z'],sum(x['z'] for x in retained)/40)
        self.assertEqual(tuple(parts['counts'].shape),(2,20,4))
        self.assertTrue(torch.equal(parts['tokens'],torch.full((2,20),55)))
        self.assertEqual(tuple(parts['gates'].shape),(20,2,9))
        torch.testing.assert_close(parts['gates'][:,:,0]/parts['gates'][:,:,8],torch.full((20,2),float(torch.sigmoid(torch.tensor(-3.))),dtype=torch.float64))
        loss=parts['ce_sum']/parts['answer_tokens']+.01*parts['lb']+.0001*parts['z'];loss.backward()
        model.gradient_audit(wrapped,detailed=True)
        for role in contract.PEAKS:
            self.assertTrue(any(p.grad.abs().sum()>0 for n,p in wrapped.named_parameters() if p.requires_grad and model.parameter_role(n,p)==role),role)
        opt=optimization.build_optimizer(wrapped,contract.geometry(1000));opt.step()
        self.assertTrue(all(p in opt.state for p in wrapped.parameters() if p.requires_grad))
        wrapped.zero_grad(set_to_none=True)
        dummy=wrapped(batch,is_real=False)
        self.assertEqual(int(dummy['tokens'].sum()),0)
        (dummy['ce_sum']+.01*dummy['lb']+.0001*dummy['z']).backward()
        self.assertTrue(all(p.grad is not None and not bool(p.grad.any()) for p in wrapped.parameters() if p.requires_grad))
        padded=copy.deepcopy(batch)
        for key in ('input_ids','attention_mask'):
            padded['post_audio_tokens_batch'][key]=torch.nn.functional.pad(padded['post_audio_tokens_batch'][key],(0,3))
        padded['response_mask_batch']=torch.nn.functional.pad(padded['response_mask_batch'],(0,3))
        wrapped.eval()
        with torch.no_grad():a=wrapped(batch);b=wrapped(padded)
        torch.testing.assert_close(a['ce_sum'],b['ce_sum'],rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(a['counts'],b['counts'],rtol=0,atol=0)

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
        self.assertAlmostEqual(values['loss'],values['ce']+.01*values['lb_mean40']+.0001*values['z_mean40'],places=10)
        for n,p in wrapped.named_parameters():torch.testing.assert_close(p,dict(reference.named_parameters())[n],rtol=2e-5,atol=2e-7,msg=n)
        self.assertTrue(values['loop_diagnostics']);self.assertIsNotNone(audit['gradient_ratio'])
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
        self.assertEqual(len(params),len(set(params)));self.assertEqual(len(opt.param_groups),7)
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
                command=[sys.executable,'-B',str(ROOT/'tests/samsone_spri_loop_cpu_worker.py'),str(path)]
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
        self.assertEqual(len(metrics[-1]['routing_counts']),2)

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
            self.assertEqual(seal['conversion']['gate_zero_identity_max_error'],0.)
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

    def test_strict_stage1_restorer_reuse_and_zero_adam_state_on_conversion(self):
        from samsone_spri_stage1_eval import runtime
        from test_samsone_spri_stage1_eval import instance as original_instance
        obj=original_instance();before={n:v.clone() for n,v in obj.model.state_dict().items()}
        args=SimpleNamespace(checkpoint='source',initial_checkpoint='released')
        with patch.object(runtime,'construct',return_value=(obj,{'strict_fixture':True})) as restore:
            converted,audit=initialization._native(args)
        self.assertEqual(restore.call_args.kwargs,{'device':'cpu','dtype':'float32'})
        self.assertEqual(restore.call_args.args[0].step,11543)
        self.assertIsInstance(restore.call_args.args[0].checkpoint,Path)
        self.assertIsInstance(restore.call_args.args[0].initial_checkpoint,Path)
        self.assertTrue(all(torch.equal(v,converted.model.state_dict()[n]) for n,v in before.items()))
        recurrent.install(converted.model);wrapped=model.TrainingModel(converted.model)
        self.assertFalse(optimization.build_optimizer(wrapped,contract.geometry(10)) .state)

    def test_checkpoint_rejects_old_schema_corrupt_inventory_and_scheduler(self):
        wrapped,_,_=tiny_bundle(self.text);g=contract.geometry(100)
        opt=optimization.build_optimizer(wrapped,g)
        parts=wrapped(self.batch());(parts['ce_sum']/parts['answer_tokens']+.01*parts['lb']+.0001*parts['z']).backward();opt.step();optimization.set_lrs(opt,1,g)
        c=dict(recipe=contract.RECIPE,geometry=g)
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))]*8,model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,c),1)
        for change in ('schema','inventory','schedule','moment'):
            altered=copy.deepcopy(saved)
            if change=='schema':altered['schema_version']=42
            if change=='inventory':altered['optimizer_inventory'].reverse()
            if change=='schedule':altered['scheduler']['next_lrs']['adapter_decay']=0.
            if change=='moment':next(iter(altered['optimizer']['state'].values()))['step'].zero_()
            with self.assertRaises(ValueError):checkpoint.validate(altered,wrapped,opt,c)

    def test_bash_launcher_cpu_failure_preflight_only_and_one_eight_gpu_submit(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=ROOT/'code/RSmol/run_samsone_spri_loop_5_20x2_5_3090.sh'
        preview=subprocess.run([bash,str(wrapper),'--check-args'],capture_output=True,text=True)
        self.assertEqual(preview.returncode,0,preview.stderr)
        self.assertIn('updates23086 warmup1155',preview.stdout);self.assertIn('adapter5e-5',preview.stdout)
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
        self.assertIn('samsone_spri_loop_5_20x2_5.preflight',cpu.read_text())
        before=vc.read_bytes();self.assertNotEqual(call(fail='7').returncode,0);self.assertEqual(vc.read_bytes(),before)

    def test_production576_1536_gqa_meta_inventory_and_short_numeric_forward(self):
        from transformers import LlamaConfig,LlamaForCausalLM
        cfg=LlamaConfig(hidden_size=576,intermediate_size=1536,num_hidden_layers=30,vocab_size=34111,
            num_attention_heads=9,num_key_value_heads=3,tie_word_embeddings=True,bos_token_id=0,eos_token_id=0)
        with torch.device('meta'):
            lm=LlamaForCausalLM(cfg)
            audio=SimpleNamespace(text_model=SimpleNamespace(model=lm))
            moe.replace_ffns(audio,initialize=False)
            before=sum(p.numel() for p in lm.parameters())
            decoder=recurrent.install(audio)
        self.assertEqual(sum(p.numel() for p in lm.parameters())-before,46696)
        self.assertEqual(len(decoder.layers),30);self.assertEqual(len(decoder.loop_adapters),20)
        self.assertEqual(decoder.layers[5].mlp.experts[0].down_proj.weight.shape,(576,1536))
        # Production dimensions, reduced test vocabulary, short real FP32 sequence.
        cfg.vocab_size=32
        lm=LlamaForCausalLM(cfg);audio=SimpleNamespace(text_model=SimpleNamespace(model=lm))
        moe.replace_ffns(audio,initialize=False);recurrent.install(audio);lm.eval()
        with torch.no_grad():out=lm(inputs_embeds=torch.randn(1,2,576),attention_mask=torch.ones(1,2,dtype=torch.long),use_cache=False)
        self.assertTrue(torch.isfinite(out.logits).all());self.assertEqual(lm.model.last_trace,contract.TRACE)
        lm.model.clear_records()

    def test_longest_row_smoke_restores_weights_rng_and_formal_optimizer(self):
        from samsone_spri_loop_5_20x2_5.smoke import node_smoke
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
        self.assertTrue(torch.isfinite(parts['ce_sum']));self.assertEqual(int(parts['tokens'][0,0]),52+len(item['post']))


if __name__=='__main__':unittest.main()
