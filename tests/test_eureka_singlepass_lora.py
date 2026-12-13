"""Real native inputs, independent recurrence/gradient controls and exact resume."""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from eureka_singlepass_lora_fixture import tiny_bundle,perturb,REFERENCE
from test_eureka_eval import processor
from samsone356m_s2_training_fixture import training_fixture
from eureka_s2_singlepass_lora_baseline import adapters,checkpoint,contract,data,model,preflight,train,staging
ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


class EurekaSinglePassTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='eureka-singlepass-training-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def batch(self,rows=2):
        fixture = training_fixture(self.folder/'s2',rows)
        bundle = tiny_bundle()
        index = data.build_index(fixture.output,REFERENCE,self.folder/'index',processor=bundle[1].processor)
        records = data.Records(index);self.addCleanup(records.close)
        dataset = data.AudioDataset(records,bundle[1])
        return bundle,data.collate([dataset[0]]),fixture,index

    def test_production_meta_full28_seven_targets_and_only_LoRA_optimizer(self):
        from eureka_audio.model import EurekaAudioConfig,EurekaSDPA
        with torch.device('meta'):
            cfg = EurekaAudioConfig.from_pretrained(REFERENCE,local_files_only=True)
            wrapped = model.TrainingModel(EurekaSDPA(cfg))
        counts = wrapped.audit()
        self.assertEqual(counts['new_total'],17432576)
        self.assertEqual(counts['original_trainable'],0)
        self.assertEqual(adapters.expected_parameters(),{'primary_lora':17432576})
        wrappers = [m for m in wrapped.modules() if isinstance(m,adapters.PrimaryLoRALinear)]
        self.assertEqual(len(wrappers),196)
        self.assertTrue(all(m.lora_a.dtype == torch.float32 and m.base.weight.dtype == torch.bfloat16 for m in wrappers))
        opt = preflight.build_optimizer(wrapped,contract.geometry(272824))
        ids = [id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(opt.param_groups),1)
        self.assertEqual(len(ids),392)
        self.assertEqual(len(ids),len(set(ids)))
        self.assertFalse(set(ids)&wrapped._original_parameter_ids)
        self.assertEqual(opt.param_groups[0]['weight_decay'],.01)
        self.assertFalse(hasattr(wrapped.eureka.backbone.model,'adapters'))

    def test_B0_native_outer_Eureka_logits_loss_and_full_audio_prefix(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        original,_,_ = tiny_bundle(wrap=False)
        reference = original.state_dict()
        state = wrapped.eureka.state_dict()
        for name,value in reference.items():
            key = name
            if name.startswith('backbone.model.layers.') and any(f'.{target}.' in name for _,target in adapters.LORA_TARGETS):
                key = name.rsplit('.',1)[0]+'.base.'+name.rsplit('.',1)[1]
            self.assertTrue(torch.equal(value,state[key]),name)
        with torch.no_grad(),model.autocast('cpu'):
            out = original(input_ids=batch['input_ids'],token_type_ids=batch['token_type_ids'],
                attention_mask=batch['attention_mask'],mel_batch_list=batch['mel_batch_list'].to(torch.bfloat16),
                labels=batch['labels'],use_cache=False,return_dict=True)
            inputs = wrapped.prepare_inputs(batch)
            hidden = wrapped.eureka.backbone.model(**inputs).last_hidden_state
            logits = wrapped.eureka.backbone.lm_head(hidden)
            self.assertTrue(torch.equal(out.logits,logits))
            torch.testing.assert_close(wrapped(batch),out.loss,atol=1e-6,rtol=1e-6)
        self.assertEqual(model.source_probe(wrapped,batch)['initial_equals_original'],True)
        perturb(wrapped)
        self.assertEqual(model.source_probe(wrapped,batch)['initial_equals_original'],'TRAINED_LORA')

    def test_BF16_single_pass_all_layers_gradients_and_frozen_audio(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        dec = wrapped.eureka.backbone.model
        frozen = model.frozen_digest(wrapped)
        calls,layer_grads,front = [],[],[]
        handles = [b.register_forward_pre_hook(lambda m,a,i=i:layer_grads.append((i,torch.is_grad_enabled())))
            for i,b in enumerate(dec.layers)]
        handles += [wrapped.eureka.audio_encoder.register_forward_hook(lambda m,a,o:front.append('whisper')),
                    wrapped.eureka.audio_moe_adaptor.register_forward_hook(lambda m,a,o:front.append('moe'))]
        for n,m in dec.named_modules():
            if isinstance(m,adapters.PrimaryLoRALinear):
                handles.append(m.register_forward_hook(lambda m,a,o,n=n:calls.append((n,o.dtype,torch.is_grad_enabled()))))
        opt = preflight.build_optimizer(wrapped,contract.geometry(2))
        try:
            loss = wrapped(batch);loss.backward()
        finally:
            for h in handles:h.remove()
        self.assertEqual(layer_grads,[(i,True) for i in range(28)])
        self.assertEqual(front,['whisper','moe']);self.assertEqual(len(calls),196)
        self.assertTrue(all(dtype == torch.bfloat16 and grad for n,dtype,grad in calls))
        for name,p in wrapped.named_parameters():
            if p.requires_grad and name.endswith('.lora_a'):
                self.assertEqual(float(p.grad.norm()),0)
        self.assertGreater(model.gradient_audit(wrapped,detailed=True)['l2'],0)
        opt.step();self.assertEqual(frozen,model.frozen_digest(wrapped))
        opt.zero_grad(set_to_none=True);wrapped(batch).backward()
        self.assertTrue(any(float(p.grad.norm()) > 0 for n,p in wrapped.named_parameters() if n.endswith('.lora_a')))
        wrapped.audit()

    def test_literal_LoRA_output_gradient_and_disabled_context_exception(self):
        torch.manual_seed(17)
        base = torch.nn.Linear(12,8,bias=True).double().requires_grad_(False)
        cfg = adapters.AdapterConfig(rank=3,alpha=6.)
        layer = adapters.PrimaryLoRALinear(base,cfg).double()
        with torch.no_grad():layer.lora_b.normal_(std=.04)
        x = torch.randn(2,5,12,dtype=torch.float64,requires_grad=True)
        expected = torch.nn.functional.linear(x,base.weight,base.bias)+((x@layer.lora_a.T)@layer.lora_b.T)*2
        actual = layer(x)
        torch.testing.assert_close(actual,expected,atol=1e-14,rtol=1e-14)
        params = [x,layer.lora_a,layer.lora_b]
        probe = torch.randn_like(actual)
        a = torch.autograd.grad((actual*probe).sum(),params,retain_graph=True)
        b = torch.autograd.grad((expected*probe).sum(),params)
        for left,right in zip(a,b):torch.testing.assert_close(left,right,atol=1e-13,rtol=1e-13)
        self.assertIsNone(base.weight.grad)
        with self.assertRaises(RuntimeError):
            with adapters.lora_enabled(layer,False):
                self.assertTrue(torch.equal(layer(x),base(x)))
                raise RuntimeError('context failure fixture')
        self.assertTrue(layer.enabled)

    def test_learned_LoRA_matches_independent_merged_native28_and_all_gradients(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
        from eureka_s2_singlepass_lora_baseline.decoder import install
        for attention in ('eager','sdpa'):
            torch.manual_seed(91)
            cfg = Qwen3Config(hidden_size=16,intermediate_size=32,num_hidden_layers=28,
                num_attention_heads=4,num_key_value_heads=2,head_dim=4,vocab_size=31,use_cache=False)
            cfg._attn_implementation = attention
            lm = Qwen3ForCausalLM(cfg).double().eval().requires_grad_(False)
            native = Qwen3Model(copy.deepcopy(cfg)).double().eval()
            native.load_state_dict(lm.model.state_dict())
            dec = install(lm,adapters.AdapterConfig(rank=2,alpha=4.))
            dec.double();perturb(lm)
            for i,block in enumerate(dec.layers):
                for parent,name in adapters.LORA_TARGETS:
                    lora = getattr(getattr(block,parent),name)
                    target = getattr(getattr(native.layers[i],parent),name)
                    with torch.no_grad():target.weight.copy_(lora.base.weight+(lora.lora_b@lora.lora_a)*lora.scale)
            ids = torch.tensor([[1,3,4,2,7,6]])
            mask = torch.ones_like(ids)
            actual = dec(input_ids=ids,attention_mask=mask).last_hidden_state
            expected = native(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            torch.testing.assert_close(actual,expected,atol=3e-10,rtol=3e-9)
            probe = torch.randn_like(actual)
            (actual*probe).sum().backward();(expected*probe).sum().backward()
            for i,block in enumerate(dec.layers):
                for parent,name in adapters.LORA_TARGETS:
                    lora = getattr(getattr(block,parent),name)
                    grad = getattr(getattr(native.layers[i],parent),name).weight.grad
                    torch.testing.assert_close(lora.lora_a.grad,lora.scale*lora.lora_b.T@grad,atol=3e-9,rtol=3e-8)
                    torch.testing.assert_close(lora.lora_b.grad,lora.scale*grad@lora.lora_a.T,atol=3e-9,rtol=3e-8)
                    self.assertIsNone(lora.base.weight.grad)
            altered = ids.clone();altered[:,3:] = 10
            with torch.no_grad():
                after = dec(input_ids=altered,attention_mask=mask).last_hidden_state
            torch.testing.assert_close(actual[:,:3],after[:,:3],atol=0,rtol=0)
            self.assertEqual(dec.last_layer_trace,contract.SCHEDULE)
            self.assertEqual(dec.last_final_norm_calls,1)
            self.assertTrue(all(not layer._forward_pre_hooks for layer in dec.layers))

    def test_checkpoint_roundtrip_rejects_loop_route_frozen_LoRA_or_LR_corruption(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        g = contract.geometry(2,1,1,1);c = dict(recipe=contract.RECIPE,geometry=g)
        opt = preflight.build_optimizer(wrapped,g)
        wrapped(batch).backward();opt.step()
        for group in opt.param_groups:group['lr'] = contract.lr_at(1,g,group['lr_group'])
        saved = checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        path = self.folder/'roundtrip.ckpt';checkpoint.save(path,saved)
        saved = torch.load(path,weights_only=True)
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,c),1)
        fresh = tiny_bundle()[0];fresh.load_state_dict(saved['state_dict'],strict=True)
        for name,p in fresh.state_dict().items():self.assertTrue(torch.equal(p,saved['state_dict'][name]),name)
        for edit in (dict(schema_version=1),dict(route='eureka_loopedqwen'),dict(epochs=2),
                     dict(precision='float32'),dict(adapter_config={**saved['adapter_config'],'rank':8})):
            with self.assertRaises(ValueError):checkpoint.validate({**saved,**edit},wrapped,opt,c)
        for kind in ('frozen','lora','moment','lr','extra_loop'):
            bad = copy.deepcopy(saved)
            if kind == 'frozen':
                key = next(k for k in bad['state_dict'] if k.startswith('eureka.audio_moe_adaptor.') and k.endswith('weight'))
                bad['state_dict'][key].add_(1)
            elif kind == 'lora':
                key = next(k for k in bad['state_dict'] if k.endswith('.lora_a'))
                bad['state_dict'][key] = bad['state_dict'][key][:1]
            elif kind == 'moment':
                key = next(iter(bad['optimizer']['state']));bad['optimizer']['state'][key]['exp_avg'].fill_(float('nan'))
            elif kind == 'lr':bad['optimizer']['param_groups'][0]['lr'] = 3e-4
            else:bad['state_dict']['eureka.backbone.model.adapters.g_state'] = torch.zeros(1)
            with self.assertRaises(ValueError,msg=kind):checkpoint.validate(bad,wrapped,opt,c)

    def test_native_data_exact_prefix_complete_answer_and_no_thinking_labels(self):
        bundle,batch,fixture,index = self.batch()
        from eureka_audio.inputs import NativeInputs
        records = data.Records(index);self.addCleanup(records.close)
        item = records[0]
        prepared,_ = NativeInputs(bundle[1].processor,REFERENCE).prepare(item['path'],item['prompt'])
        prefix = prepared['input_ids'].shape[1]
        self.assertTrue(torch.equal(batch['input_ids'][:,:prefix],prepared['input_ids']))
        self.assertTrue(torch.equal(batch['mel_batch_list'],prepared['mels']))
        self.assertTrue(bool((batch['labels'][:,:prefix] == -100).all()))
        targets = batch['labels'][batch['labels'] != -100].tolist()
        self.assertEqual(targets,item['answer_ids']);self.assertEqual(targets[-1],151645)
        self.assertEqual(bundle[1].processor.tokenizer.decode(targets[:-1]),item['target'])
        self.assertIn('Car',item['target'])
        self.assertEqual(batch['token_type_ids'].shape,batch['input_ids'].shape)
        with self.assertRaises(ValueError):data.collate([batch,batch])

    def test_geometry_lr_tail_coverage(self):
        g = contract.geometry(272824)
        self.assertEqual((g['global_batch_size'],g['steps_per_epoch'],g['total_steps'],g['warmup_steps']),(32,8526,8526,427))
        self.assertEqual(g['checkpoint_steps'],[4263,8526])
        self.assertEqual([contract.lr_at(i,g) for i in (0,426,8525)],[1e-6,1e-4,1e-5])
        from eureka_s2_l9_15attn2_l18_26x2_options_answer import contract as reference
        for step in range(g['total_steps']):
            self.assertEqual(contract.lr_at(step,g),reference.lr_at(step,g,'other'))
        for rows in (1,7,8,24,31,32,33,65):
            geo = contract.geometry(rows)
            got = [i for u in range(geo['steps_per_epoch']) for r in range(8)
                for micro in train.update_indices(list(range(rows)),u,r,geo) for i in micro]
            self.assertEqual(sorted(got),list(range(rows)))

    def test_real2048_GQA_BF16_seven_projection_backward(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        cfg = Qwen3Config(hidden_size=2048,intermediate_size=6144,num_hidden_layers=1,
            num_attention_heads=16,num_key_value_heads=8,head_dim=128,vocab_size=31,use_cache=False)
        cfg._attn_implementation = 'sdpa'
        native = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval().requires_grad_(False)
        original = list(native.parameters())
        for parent,name in adapters.LORA_TARGETS:
            owner = getattr(native.model.layers[0],parent)
            setattr(owner,name,adapters.PrimaryLoRALinear(getattr(owner,name),adapters.AdapterConfig()))
        with torch.no_grad():
            for n,p in native.named_parameters():
                if n.endswith('.lora_b'):p.normal_(std=.001)
        x = torch.randn(1,4,2048,dtype=torch.bfloat16)*.1
        with model.autocast('cpu'):
            output = native.model(inputs_embeds=x,attention_mask=torch.ones(1,4,dtype=torch.long),use_cache=False)
            loss = (output.last_hidden_state.float()*torch.randn_like(x).float()).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in original))
        self.assertEqual(native.model.layers[0].self_attn.k_proj.out_features,1024)
        for parent,name in adapters.LORA_TARGETS:
            wrapper = getattr(getattr(native.model.layers[0],parent),name)
            for p in (wrapper.lora_a,wrapper.lora_b):
                self.assertEqual(p.grad.dtype,torch.float32)
                self.assertTrue(bool(torch.isfinite(p.grad).all()))
                self.assertGreater(float(p.grad.norm()),0)

    def test_real_bash_submission_preflight_failure_and_eight_rank_compute_chain(self):
        import shlex
        bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
        shim = self.folder/'bin';shim.mkdir()
        conda = self.folder/'conda/etc/profile.d';conda.mkdir(parents=True)
        (conda/'conda.sh').write_text('conda() { printf "conda:%s\\n" "$*" >> "$MOCK_LOG"; }\n',encoding='utf-8',newline='\n')
        log = self.folder/'calls.log';vclog = self.folder/'vc.args';pylog = self.folder/'python.args';torchlog = self.folder/'torchrun.args'
        (shim/'python').write_text('''#!/usr/bin/env bash
printf '%s\\0' "$@" >> "$MOCK_PY_LOG"
printf 'python\\n' >> "$MOCK_LOG"
if [[ " $* " == *"eureka_s2_singlepass_lora_baseline.preflight"* && "${MOCK_FAIL:-0}" == 1 ]]; then exit 7; fi
if [[ " $* " == *"print(load_sealed"*"output_root"* ]]; then printf '%s\\n' "$MOCK_OUTPUT"; fi
if [[ " $* " == *"print(load_sealed"*"audio_read_mode"* ]]; then printf '%s\\n' shared; fi
exit 0
''',encoding='utf-8',newline='\n')
        for name,target in (('vc','MOCK_VC_LOG'),('torchrun','MOCK_TORCH_LOG')):
            (shim/name).write_text(f'#!/usr/bin/env bash\nprintf \'%s\\0\' "$@" >> "${target}"\nprintf \'{name}\\n\' >> "$MOCK_LOG"\n',encoding='utf-8',newline='\n')
        (shim/'flock').write_text('#!/usr/bin/env bash\nexit 0\n',encoding='utf-8',newline='\n')
        helper = self.folder/'start.sh'
        prefix = '$(cygpath -u "$MOCK_BIN")' if os.name == 'nt' else '$MOCK_BIN'
        helper.write_text('#!/usr/bin/env bash\nSHIM_PATH='+prefix+'\nexport PATH="$SHIM_PATH:$PATH"\n'
            'hash -r\n[[ "$(command -v python)" == "$SHIM_PATH/python" && "$(command -v vc)" == "$SHIM_PATH/vc" ]] || exit 21\n'
            'exec bash "$MOCK_ENTRY" "$@"\n',encoding='utf-8',newline='\n')
        env = {**os.environ,'EUREKA_CONDA_BASE':str(self.folder/'conda'),'MOCK_BIN':str(shim).replace('\\','/'),
            'MOCK_ENTRY':str(contract.ROOT/'run_eureka_s2_singlepass_lora_baseline_8gpu_3090.sh'),
            'MOCK_LOG':str(log),'MOCK_VC_LOG':str(vclog),'MOCK_PY_LOG':str(pylog),'MOCK_TORCH_LOG':str(torchlog),
            'MOCK_OUTPUT':str(self.folder/'output with spaces')}
        def run(*args,extra=None):
            return subprocess.run([bash,str(helper),*args],env={**env,**(extra or {})},text=True,capture_output=True,timeout=30)
        checked = run('--check-args');self.assertEqual(checked.returncode,0,checked.stderr)
        self.assertIn('gpus=8',checked.stdout);self.assertIn('epochs1',checked.stdout)
        self.assertIn('bf16_1epoch_gbs32',checked.stdout);self.assertFalse(vclog.exists())
        failed = run(extra={'MOCK_FAIL':'1'});self.assertNotEqual(failed.returncode,0);self.assertFalse(vclog.exists())
        ready = run('--preflight-only');self.assertEqual(ready.returncode,0,ready.stderr);self.assertFalse(vclog.exists())
        formal = run('--output-dir',str(self.folder/'formal with spaces'))
        self.assertEqual(formal.returncode,0,formal.stderr)
        args = vclog.read_bytes().decode().split('\0')[:-1]
        self.assertEqual(args.count('submit'),1)
        for key,value in (('-p','pdgpu-3090'),('-g','8'),('-c','64'),('-m','256G'),('-n','1')):
            self.assertEqual(args[args.index(key)+1],value)
        self.assertEqual(shlex.split(args[args.index('--cmd')+1])[:2],['bash','eureka_s2_singlepass_lora_baseline/run.sh'])
        self.assertIn('conda:activate Eureka',log.read_text())
        env['MOCK_ENTRY'] = str(contract.PACKAGE/'run.sh')
        compute = run(str(self.folder/'fixture config.json'))
        self.assertEqual(compute.returncode,0,compute.stderr)
        launched = torchlog.read_bytes().decode().split('\0')[:-1]
        self.assertIn('--nproc_per_node=8',launched)
        self.assertIn('eureka_s2_singlepass_lora_baseline.train',launched)
        self.assertNotIn('--stage-root',launched)

    def test_preflight_uses_native_sealed_S2_and_does_not_decode_audio(self):
        fixture = training_fixture(self.folder/'s2',2);bundle = tiny_bundle()
        args = SimpleNamespace(data_dir=fixture.output,model_dir=REFERENCE,output_root=self.folder/'out',
            index_cache_root=self.folder/'cache',config_output=self.folder/'admission.json',resume_checkpoint=None,
            stage_workers=2,loader_workers=2,audio_read_mode='shared')
        with patch.object(data,'build_index',wraps=data.build_index) as index_call, \
             patch('eureka_audio.assets.processor_check',return_value=bundle[1].processor), \
             patch.object(model,'build',return_value=bundle), \
             patch('eureka_audio.audio.load_audio',side_effect=AssertionError('no decode')):
            config = preflight.prepare(args)
        self.assertEqual(config['status'],'READY_FOR_GPU');self.assertTrue(index_call.called)
        self.assertEqual(config['contract']['geometry']['epochs'],1)
        self.assertFalse(config['contract']['recipe']['enable_thinking'])

    def test_staging_raw_bytes_and_owner_guard(self):
        bundle,batch,fixture,index = self.batch()
        records = data.Records(index);self.addCleanup(records.close)
        root = self.folder/'stage'
        with patch.object(staging,'validate_root',lambda p:Path(p)),patch.object(staging,'remaining_memory',return_value=None), \
             patch.object(staging.shutil,'disk_usage',return_value=SimpleNamespace(free=2**50)):
            producer = staging.Stager(records,root,'fixture')
            try:
                producer.thread.join(timeout=15);self.assertTrue(producer.complete);self.assertIsNone(producer.error)
                for path in (fixture.avwav,fixture.mcqwav):
                    self.assertEqual(path.read_bytes(),(root/staging.local_name(str(path.resolve()))).read_bytes())
                with self.assertRaises(ValueError):staging.cleanup(root,'wrong')
            finally:
                producer.close();staging.cleanup(root,'fixture')

    def test_actual_two_rank_BF16_training_and_full_resume_exactness(self):
        bundle,batch,fixture,index = self.batch(rows=5)
        seal = data.verify_index(index)
        g = contract.geometry(5,2,1,2)  # Explicit small geometry: last window has an empty rank.
        c = dict(recipe=contract.RECIPE,code=contract.code_identity(),geometry=g,
            index_seal=seal['seal_sha256'],dataset_seal=seal['binding']['dataset_seal'])
        config = dict(contract=c,index_dir=str(index),data_dir=str(fixture.output),model_dir=str(REFERENCE),
            output_root=str(self.folder/'continuous'),resume_checkpoint=None,resume_step=0,
            loader_workers=2,stage_workers=2,audio_read_mode='shared')
        def launch(value,stop=None):
            path = self.folder/f'worker_{time.time_ns()}.json';path.write_text(json.dumps(value),encoding='utf-8')
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port = sock.getsockname()[1]
            env = {**os.environ,'PYTHONPATH':os.pathsep.join(sys.path),'USE_LIBUV':'0','MASTER_ADDR':'127.0.0.1',
                'MASTER_PORT':str(port),'WORLD_SIZE':'2','OMP_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
            jobs,streams = [],[]
            try:
                for rank in range(2):
                    log = self.folder/f'worker_{time.time_ns()}_{rank}.log';stream = log.open('wb');streams.append((stream,log))
                    cmd = [sys.executable,'-B',str(ROOT/'tests/eureka_singlepass_lora_cpu_worker.py'),str(path)]
                    if stop is not None:cmd.append(str(stop))
                    jobs.append(subprocess.Popen(cmd,env={**env,'RANK':str(rank),'LOCAL_RANK':str(rank)},
                        stdout=stream,stderr=subprocess.STDOUT))
                for job,(_,log) in zip(jobs,streams):
                    self.assertEqual(job.wait(timeout=240),0,log.read_text(encoding='utf-8',errors='replace')[-16000:])
            finally:
                for job in jobs:
                    if job.poll() is None:job.kill()
                    job.wait()
                for stream,_ in streams:stream.close()
        launch(config)
        root = Path(config['output_root'])/'formal'
        report = json.loads((root/'training_report.json').read_text())
        self.assertEqual((report['epochs'],report['total_training_rows']),(1,5))
        expected = torch.load(root/'checkpoints/model--step-2.ckpt',weights_only=True)
        for stop in (1,):
            other = {**config,'output_root':str(self.folder/f'resume{stop}')}
            launch(other,stop)
            original = Path(other['output_root'])/'formal/checkpoints'/f'model--step-{stop}.ckpt'
            other.update(resume_checkpoint=str(original),resume_step=stop)
            launch(other)
            actual = torch.load(Path(other['output_root'])/'formal/checkpoints/model--step-2.ckpt',weights_only=True)
            for n,v in expected['state_dict'].items():self.assertTrue(torch.equal(v,actual['state_dict'][n]),n)
            for key,state in expected['optimizer']['state'].items():
                for n,v in state.items():self.assertTrue(torch.equal(v,actual['optimizer']['state'][key][n]),f'{key}:{n}')
            self.assertEqual(expected['optimizer']['param_groups'],actual['optimizer']['param_groups'])
            self.assertEqual(expected['scheduler'],actual['scheduler'])
            self.assertEqual(expected['cursor'],actual['cursor'])
            for a,b in zip(expected['random_state_by_rank'],actual['random_state_by_rank']):
                self.assertEqual(a['python'],b['python'])
                self.assertTrue(torch.equal(a['torch'],b['torch']))
                self.assertTrue(torch.equal(a['numpy'][1],b['numpy'][1]))
                self.assertEqual(a['numpy'][0],b['numpy'][0])
                self.assertEqual(a['numpy'][2:],b['numpy'][2:])
            LAST_RESUME_COMPARISONS.append(dict(resumed_step=stop,final_step=2,model_and_AdamW_equal=True,
                max_abs_error=0.,scheduler_and_cursor_equal=True,all_rank_RNG_equal=True))
