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
from eureka_loopedqwen_fixture import tiny_bundle,perturb,REFERENCE
from test_eureka_eval import processor
from samsone356m_s2_training_fixture import training_fixture
from eureka_s2_l9_21x3_loopedqwen import adapters,checkpoint,contract,data,model,preflight,train,staging
ROOT = Path(__file__).resolve().parents[1]


class EurekaLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='eureka-loop-training-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def batch(self,rows=2):
        fixture = training_fixture(self.folder/'s2',rows)
        bundle = tiny_bundle()
        index = data.build_index(fixture.output,REFERENCE,self.folder/'index',processor=bundle[1].processor)
        records = data.Records(index);self.addCleanup(records.close)
        dataset = data.AudioDataset(records,bundle[1])
        return bundle,data.collate([dataset[0]]),fixture,index

    def test_production_meta_inventory_freeze_dtype_and_unique_optimizer(self):
        from eureka_audio.model import EurekaAudioConfig,EurekaSDPA
        with torch.device('meta'):
            cfg = EurekaAudioConfig.from_pretrained(REFERENCE,local_files_only=True)
            wrapped = model.TrainingModel(EurekaSDPA(cfg))
        counts = wrapped.audit()
        self.assertEqual(counts['new_total'],18340928)
        self.assertEqual(sum(adapters.expected_parameters().values()),18340928)
        opt = preflight.build_optimizer(wrapped,contract.geometry(272824))
        ids = [id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertFalse(set(ids)&wrapped._original_parameter_ids)
        self.assertEqual([g['weight_decay'] for g in opt.param_groups],[0.,.01])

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

    def test_native_hf_T1_init_T3_and_masked_loss(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        self.assertEqual(model.source_probe(wrapped,batch)['status'],'PASS')
        decoder = wrapped.eureka.backbone.model
        with torch.no_grad(),model.autocast('cpu'):
            inputs = wrapped.prepare_inputs(batch)
            single = decoder(**inputs,num_passes=1).last_hidden_state
            triple = decoder(**inputs).last_hidden_state
            self.assertTrue(torch.equal(single,triple))
            selected_loss = wrapped.loss_from_hidden(triple,batch['labels'])
            logits = wrapped.eureka.backbone.lm_head(triple).float()
            literal_loss = torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),
                batch['labels'][:,1:].reshape(-1),ignore_index=-100)
            torch.testing.assert_close(selected_loss,literal_loss,atol=1e-6,rtol=1e-6)
        perturb(wrapped)
        self.assertEqual(model.source_probe(wrapped,batch)['native_T1_equal'],True)

    def test_bf16_forward_fp32_added_gradients_and_frozen_state(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        frozen = model.frozen_digest(wrapped)
        d = wrapped.eureka.backbone.model
        hits,states = [],[]
        handles = [b.register_forward_pre_hook(lambda m,a,i=i:hits.append((i,torch.is_grad_enabled()))) for i,b in enumerate(d.layers)]
        handle = d.adapters.workspace_entry.register_forward_hook(lambda m,a,o:states.append((a[1],o)))
        opt = preflight.build_optimizer(wrapped,contract.geometry(2))
        try:
            loss = wrapped(batch);loss.backward()
        finally:
            for h in handles:h.remove()
            handle.remove()
        self.assertEqual([i for i,g in hits],list(contract.SCHEDULE))
        self.assertFalse(any(g for i,g in hits[:21]));self.assertTrue(all(g for i,g in hits[21:]))
        self.assertFalse(states[0][0].requires_grad);self.assertTrue(states[1][0].requires_grad)
        self.assertEqual(states[1][1].dtype,torch.bfloat16)
        self.assertGreater(model.gradient_audit(wrapped,detailed=True)['l2'],0)
        opt.step();self.assertEqual(frozen,model.frozen_digest(wrapped))
        opt.zero_grad(set_to_none=True);wrapped(batch).backward()
        self.assertGreater(float(d.adapters.workspace_entry.entry_b.grad.norm()),0)
        self.assertTrue(bool((d.adapters.workspace_entry.g_state_pass.grad[2:] == 0).all()))
        wrapped.audit()

    def test_fp64_entry_mixer_and_conditioned_lora_literal_output_and_gradients(self):
        torch.manual_seed(7)
        cfg = adapters.AdapterConfig(entry_rank=3,mixer_rank=3,lora_rank=2,coda_lora_rank=2)
        entry = adapters.WorkspaceEntry(6,cfg).double()
        mix = adapters.CrossPassMixer(6,cfg).double()
        base = torch.nn.Linear(6,5,bias=False).double().requires_grad_(False)
        lora = adapters.LoRALinear(base,2,cfg,conditioned=True).double()
        for module in (entry,mix,lora):
            with torch.no_grad():
                for n,p in module.named_parameters():
                    if p.requires_grad:p.normal_(std=.15)
        a = torch.randn(1,4,6,dtype=torch.float64,requires_grad=True)
        prev = torch.randn_like(a,requires_grad=True)
        norm = lambda x,w:x*torch.rsqrt(x.square().mean(-1,keepdim=True)+cfg.norm_eps)*w
        ns,na = norm(prev,entry.norm_s.weight),norm(a,entry.norm_a.weight)
        matched = ns*torch.sqrt(a.square().mean(-1,keepdim=True)+1e-6)/torch.sqrt(ns.square().mean(-1,keepdim=True)+1e-6)
        gs = entry.g_state_base+entry.g_state_pass[0]+entry.g_state_rem[1]
        gm = entry.g_mix_base+entry.g_mix_pass[0]+entry.g_mix_rem[1]
        expected = a+torch.tanh(gs)*(matched-a)+gm*((torch.cat((ns,na),-1)@entry.entry_a.T)@entry.entry_b.T)
        actual = entry(a,prev,0,1)
        torch.testing.assert_close(actual,expected,atol=2e-15,rtol=2e-15)
        gamma = mix.gamma+mix.gamma_pass[0]+mix.gamma_rem[1]
        dk = mix.delta_kappa+mix.dkappa_pass[0]+mix.dkappa_rem[1]
        expected = expected+dk*expected+gamma*((norm(prev,mix.norm.weight)@mix.mix_a.T)@mix.mix_b.T)
        actual = mix(actual,prev,0,1)
        gate = 1+lora.pass_delta[0]+lora.rem_delta[1]
        expected = expected@base.weight.T+(((expected@lora.lora_a.T)*gate)@lora.lora_b.T)*lora.scale
        lora._context = (True,0,1)
        actual = lora(actual)
        torch.testing.assert_close(actual,expected,atol=2e-15,rtol=2e-15)
        params = [a,prev]+[p for m in (entry,mix,lora) for p in m.parameters() if p.requires_grad]
        probe = torch.randn_like(actual)
        left = torch.autograd.grad((actual*probe).sum(),params,retain_graph=True)
        right = torch.autograd.grad((expected*probe).sum(),params)
        for x,y in zip(left,right):torch.testing.assert_close(x,y,atol=2e-14,rtol=2e-13)

    def test_geometry_lr_tail_coverage(self):
        g = contract.geometry(272824)
        self.assertEqual((g['global_batch_size'],g['steps_per_epoch'],g['total_steps'],g['warmup_steps']),(32,8526,17052,853))
        self.assertEqual(g['checkpoint_steps'],[4263,8526,12789,17052])
        self.assertEqual([contract.lr_at(i,g) for i in (0,852,17051)],[5e-6,1e-4,5e-6])
        for rows in (1,7,8,24,31,32,33,65):
            geo = contract.geometry(rows)
            got = [i for u in range(geo['steps_per_epoch']) for r in range(8)
                for micro in train.update_indices(list(range(rows)),u,r,geo) for i in micro]
            self.assertEqual(sorted(got),list(range(rows)))

    def test_independent_unrolled_core_gradients_sum_and_causality(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from transformers.models.qwen3.modeling_qwen3 import create_causal_mask
        from eureka_s2_l9_21x3_loopedqwen.recurrent import install
        torch.manual_seed(12)
        cfg = Qwen3Config(hidden_size=16,intermediate_size=32,num_hidden_layers=28,
            num_attention_heads=4,num_key_value_heads=2,head_dim=4,vocab_size=31,use_cache=False)
        cfg._attn_implementation = 'sdpa'
        lm = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
        rec = install(lm,adapters.AdapterConfig(entry_rank=4,mixer_rank=4,lora_rank=2,coda_lora_rank=2))
        perturb(lm)
        ref = copy.deepcopy(rec)
        banks = [copy.deepcopy(ref.layers[8:21]) for _ in range(2)]
        x = torch.randn(1,6,16);mask = torch.ones(1,6,dtype=torch.long)
        pos = torch.arange(6)
        kw = dict(attention_mask=create_causal_mask(config=cfg,input_embeds=x,attention_mask=mask,
            cache_position=pos,past_key_values=None,position_ids=pos[None]),position_ids=pos[None],
            past_key_values=None,cache_position=pos,position_embeddings=ref.rotary_emb(x,pos[None]),use_cache=False)
        with torch.no_grad():
            anchor = x
            for layer in ref.layers[:8]:anchor = layer(anchor,**kw)
            previous = anchor
            for layer in ref.layers[8:21]:previous = layer(previous,**kw)
        for p,(pi,ri) in enumerate(((0,1),(1,0))):
            hidden = ref.adapters.workspace_entry(anchor,previous,pi,ri)
            for mix,layer in zip(ref.adapters.mixers,banks[p]):
                hidden = mix(hidden,previous,pi,ri)
                with adapters.lora_context(layer,active=True,p_idx=pi,rem_idx=ri):hidden = layer(hidden,**kw)
            previous = hidden
        for layer in ref.layers[21:]:
            with adapters.lora_context(layer,active=True):hidden = layer(hidden,**kw)
        expected = ref.norm(hidden)
        actual = rec(inputs_embeds=x,attention_mask=mask).last_hidden_state
        torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)
        probe = torch.randn_like(actual)
        (actual*probe).sum().backward();(expected*probe).sum().backward()
        for j,layer in enumerate(rec.layers[8:21]):
            for n,p in layer.named_parameters():
                if p.requires_grad:
                    parts = [dict(bank[j].named_parameters())[n].grad for bank in banks]
                    torch.testing.assert_close(p.grad,sum(parts),atol=3e-7,rtol=4e-5,msg=f'core{j}:{n}')
        for n,p in rec.adapters.named_parameters():
            torch.testing.assert_close(p.grad,dict(ref.adapters.named_parameters())[n].grad,atol=3e-7,rtol=4e-5,msg=n)
        for i,layer in enumerate(rec.layers[21:]):
            for n,p in layer.named_parameters():
                if p.requires_grad:
                    torch.testing.assert_close(p.grad,dict(ref.layers[21+i].named_parameters())[n].grad,atol=3e-7,rtol=4e-5,msg=n)
        altered = x.clone();altered[:,3:] += 10
        with torch.no_grad():
            before = rec(inputs_embeds=x,attention_mask=mask).last_hidden_state
            after = rec(inputs_embeds=altered,attention_mask=mask).last_hidden_state
        torch.testing.assert_close(before[:,:3],after[:,:3],atol=0,rtol=0)
        with self.assertRaises(RuntimeError):
            with adapters.lora_context(rec.layers[8],active=True,p_idx=1,rem_idx=0):
                raise RuntimeError('explicit exception fixture')
        self.assertTrue(all(m._context == (False,None,None) for m in rec.modules() if isinstance(m,adapters.LoRALinear)))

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
if [[ " $* " == *"eureka_s2_l9_21x3_loopedqwen.preflight"* && "${MOCK_FAIL:-0}" == 1 ]]; then exit 7; fi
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
            'MOCK_ENTRY':str(contract.ROOT/'run_eureka_s2_l9_21x3_loopedqwen_8gpu_5090.sh'),
            'MOCK_LOG':str(log),'MOCK_VC_LOG':str(vclog),'MOCK_PY_LOG':str(pylog),'MOCK_TORCH_LOG':str(torchlog),
            'MOCK_OUTPUT':str(self.folder/'output with spaces')}
        def run(*args,extra=None):
            return subprocess.run([bash,str(helper),*args],env={**env,**(extra or {})},text=True,capture_output=True,timeout=30)
        checked = run('--check-args');self.assertEqual(checked.returncode,0,checked.stderr)
        self.assertIn('gpus=8',checked.stdout);self.assertFalse(vclog.exists())
        failed = run(extra={'MOCK_FAIL':'1'});self.assertNotEqual(failed.returncode,0);self.assertFalse(vclog.exists())
        ready = run('--preflight-only');self.assertEqual(ready.returncode,0,ready.stderr);self.assertFalse(vclog.exists())
        formal = run('--output-dir',str(self.folder/'formal with spaces'))
        self.assertEqual(formal.returncode,0,formal.stderr)
        args = vclog.read_bytes().decode().split('\0')[:-1]
        self.assertEqual(args.count('submit'),1)
        for key,value in (('-p','pdgpu-5090'),('-g','8'),('-c','64'),('-m','256G'),('-n','1')):
            self.assertEqual(args[args.index(key)+1],value)
        self.assertEqual(shlex.split(args[args.index('--cmd')+1])[:2],['bash','eureka_s2_l9_21x3_loopedqwen/run.sh'])
        self.assertIn('conda:activate Eureka',log.read_text())
        env['MOCK_ENTRY'] = str(contract.PACKAGE/'run.sh')
        compute = run(str(self.folder/'fixture config.json'))
        self.assertEqual(compute.returncode,0,compute.stderr)
        launched = torchlog.read_bytes().decode().split('\0')[:-1]
        self.assertIn('--nproc_per_node=8',launched)
        self.assertIn('eureka_s2_l9_21x3_loopedqwen.train',launched)
        self.assertNotIn('--stage-root',launched)

    def test_checkpoint_roundtrip_and_reject_frozen_old_recipe_or_condition_corruption(self):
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
        for n,v in fresh.state_dict().items():self.assertTrue(torch.equal(v,saved['state_dict'][n]),n)
        for edit in (dict(schema_version=4),dict(precision='float32'),dict(cursor=[2,0]),dict(epochs=3),dict(route='samsone')):
            with self.assertRaises(ValueError):checkpoint.validate({**saved,**edit},wrapped,opt,c)
        bad = copy.deepcopy(saved)
        key = next(k for k in bad['state_dict'] if k.endswith('.base.weight'))
        bad['state_dict'][key].add_(1)
        with self.assertRaisesRegex(ValueError,'frozen initialization'):checkpoint.validate(bad,wrapped,opt,c)
        bad = copy.deepcopy(saved);key = next(k for k in bad['state_dict'] if k.endswith('.pass_delta'))
        bad['state_dict'][key] = bad['state_dict'][key][:2]
        with self.assertRaisesRegex(ValueError,'invalid model tensor'):checkpoint.validate(bad,wrapped,opt,c)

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
        self.assertEqual(config['contract']['geometry']['epochs'],2)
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
                    cmd = [sys.executable,'-B',str(ROOT/'tests/eureka_loopedqwen_cpu_worker.py'),str(path)]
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
        self.assertEqual((report['epochs'],report['total_training_rows']),(2,10))
        expected = torch.load(root/'checkpoints/model--step-4.ckpt',weights_only=True)
        for stop in (1,2):
            other = {**config,'output_root':str(self.folder/f'resume{stop}')}
            launch(other,stop)
            original = Path(other['output_root'])/'formal/checkpoints'/f'model--step-{stop}.ckpt'
            other.update(resume_checkpoint=str(original),resume_step=stop)
            launch(other)
            actual = torch.load(Path(other['output_root'])/'formal/checkpoints/model--step-4.ckpt',weights_only=True)
            for n,v in expected['state_dict'].items():self.assertTrue(torch.equal(v,actual['state_dict'][n]),n)
            for key,state in expected['optimizer']['state'].items():
                for n,v in state.items():self.assertTrue(torch.equal(v,actual['optimizer']['state'][key][n]),f'{key}:{n}')
