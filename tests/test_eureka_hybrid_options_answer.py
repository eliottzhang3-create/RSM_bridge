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
from eureka_hybrid_options_answer_fixture import tiny_bundle,perturb,REFERENCE
from test_eureka_eval import processor
from samsone356m_s2_training_fixture import training_fixture
from eureka_s2_l9_15attn2_l18_26x2_options_answer import adapters,checkpoint,contract,data,model,preflight,train,staging
ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


class EurekaHybridOptionsAnswerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='eureka-hybrid-options-answer-training-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def batch(self,rows=2):
        fixture = training_fixture(self.folder/'s2',rows)
        bundle = tiny_bundle()
        index = data.build_index(fixture.output,REFERENCE,self.folder/'index',processor=bundle[1].processor)
        records = data.Records(index);self.addCleanup(records.close)
        dataset = data.AudioDataset(records,bundle[1])
        return bundle,data.collate([dataset[0]]),fixture,index

    def decoder(self,attention='eager',width=16,production=False):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import install
        torch.manual_seed(1234)
        cfg = Qwen3Config(hidden_size=width,intermediate_size=3*width,num_hidden_layers=28,
            num_attention_heads=16 if production else 4,num_key_value_heads=8 if production else 2,
            head_dim=128 if production else width//4,vocab_size=31,use_cache=False)
        cfg._attn_implementation = attention
        lm = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval().requires_grad_(False)
        ac = adapters.AdapterConfig() if production else adapters.AdapterConfig(primary_rank=2,primary_alpha=4.,
            inner_rank=2,inner_alpha=4.,outer_rank=2,outer_alpha=4.)
        return install(lm,ac)

    def test_production_meta_inventory_and_optimizer_excludes_all_originals(self):
        from eureka_audio.model import EurekaAudioConfig,EurekaSDPA
        with torch.device('meta'):
            wrapped = model.TrainingModel(EurekaSDPA(EurekaAudioConfig.from_pretrained(REFERENCE,local_files_only=True)))
        counts = wrapped.audit()
        self.assertEqual(counts['new_total'],28856320)
        self.assertEqual(adapters.expected_parameters(),dict(primary_lora=17432576,outer_lora=5603328,
            inner_lora=1605632,reentry_norm_step_beta=4200448,inner_gates=14336))
        opt = preflight.build_optimizer(wrapped,contract.geometry(272824))
        params = [p for group in opt.param_groups for p in group['params']]
        self.assertEqual(len(params),len({id(p) for p in params}))
        self.assertFalse({id(p) for p in params}&wrapped._original_parameter_ids)
        self.assertEqual([g['weight_decay'] for g in opt.param_groups],[.01,0.])
        self.assertEqual(counts['original_trainable'],0)

    def test_primary_values_original_state_and_CPU_RNG_exactly_match_baseline(self):
        from eureka_singlepass_lora_fixture import tiny_bundle as baseline
        old = baseline()[0];old_rng = torch.get_rng_state().clone()
        new = tiny_bundle()[0];new_rng = torch.get_rng_state().clone()
        state = new.state_dict()
        for name,value in old.state_dict().items():
            key = name
            if name.endswith(('.lora_a','.lora_b')):
                key = name.rsplit('.',1)[0]+'.banks.primary.'+name.rsplit('.',1)[1]
            self.assertTrue(torch.equal(value,state[key]),name)
        self.assertTrue(torch.equal(old_rng,new_rng))
        from eureka_s2_singlepass_lora_baseline.model import primary_digest as reference
        self.assertEqual(reference(old),model.primary_digest(new))

    def test_options_offsets_readout_included_without_changing_native_tokens(self):
        bundle,batch,_,index = self.batch()
        records = data.Records(index);self.addCleanup(records.close)
        item = records[0]
        o,p = int(batch['options_start']),int(batch['answer_start'])
        self.assertEqual(int(torch.where(batch['labels'][0] != -100)[0][0]),p+1)
        self.assertEqual(int(batch['labels'][0,p]),-100)
        self.assertIn('a)',bundle[1].processor.tokenizer.decode(batch['input_ids'][0,o:o+2]))
        self.assertTrue(bundle[1].processor.tokenizer.decode(batch['input_ids'][0,p:p+1]).isspace())
        from eureka_s2_singlepass_lora_baseline import data as baseline
        original = baseline.encode_record(next(__import__('mizar_s3_data_prepare.io_utils',fromlist=['iter_rows']).iter_rows(
            Path(records.seal['binding']['dataset_dir'])/'train.json')),bundle[1].processor)
        for k in ('before_audio','after_audio','answer_ids','prompt','target'):self.assertEqual(original[k],item[k])
        self.assertFalse(bool((batch['token_type_ids'][:,o:] == 3).any()))
        self.assertEqual(model.source_probe(bundle[0],batch)['attention_calls'],44)

    def test_reentry_FP64_literal_formula_and_all_gradients(self):
        ac = adapters.AdapterConfig()
        entry = adapters.HybridAdapters(6,ac,torch.device('cpu')).double()
        u = torch.randn(1,3,6,dtype=torch.float64,requires_grad=True)
        y = torch.randn_like(u,requires_grad=True)
        with torch.no_grad():entry.reentry.weight.normal_(std=.1);entry.beta_logits.normal_(std=.2)
        actual,parts = entry.enter(u,y)
        z = (y-u)@entry.reentry.weight.T
        normalized = z*torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)*entry.norm.weight
        expected = u+entry.beta_logits.sigmoid()*normalized+entry.step_embedding
        torch.testing.assert_close(actual,expected,atol=1e-14,rtol=1e-14)
        parameters = [u,y]+list(entry.parameters())
        # Unused per-layer inner gates belong to a separate path.
        a = torch.autograd.grad(actual.sum(),parameters,allow_unused=True,retain_graph=True)
        b = torch.autograd.grad(expected.sum(),parameters,allow_unused=True)
        for left,right in zip(a,b):
            if left is None:self.assertIsNone(right)
            else:torch.testing.assert_close(left,right,atol=1e-13,rtol=1e-13)

    def test_independent_effective_QKV_RoPE_FFN_oracle_outputs_and_all_gradients(self):
        from eureka_hybrid_options_answer_oracle import forward as oracle
        dec = self.decoder().double().eval();perturb(dec)
        reference = copy.deepcopy(dec)
        x = torch.randn(1,8,16,dtype=torch.float64,requires_grad=True)*.1
        y = x.detach().clone().requires_grad_(True)
        actual = dec(inputs_embeds=x,attention_mask=torch.ones(1,8,dtype=torch.long),options_start=2,answer_start=5).last_hidden_state
        expected = oracle(reference,y,2,5)
        torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
        probe = torch.randn_like(actual)
        (actual*probe).sum().backward();(expected*probe).sum().backward()
        for name,p in dec.named_parameters():
            if p.requires_grad:
                other = dict(reference.named_parameters())[name]
                self.assertIsNotNone(p.grad,name);self.assertIsNotNone(other.grad,name)
                torch.testing.assert_close(p.grad,other.grad,atol=8e-5,rtol=8e-4,msg=name)

    def test_trajectory_banks_Prefix_KV_attachment_and_options_answer_exit(self):
        dec = self.decoder('sdpa').double().eval();perturb(dec)
        x = torch.randn(1,9,16,dtype=torch.float64,requires_grad=True)*.1
        observed = {}
        def observer(kind,value):
            observed.setdefault(kind,[]).append(value)
            if kind == 'reentry':
                for prefix in value['prefixes'].values():prefix.key.retain_grad();prefix.value.retain_grad()
            if kind == 'inner':value['prefix'].key.retain_grad();value['prefix'].value.retain_grad()
        out = dec(inputs_embeds=x,attention_mask=torch.ones(1,9,dtype=torch.long),options_start=3,answer_start=6,observer=observer)
        self.assertEqual(dec.last_layer_trace,contract.BLOCK_SCHEDULE)
        self.assertEqual(len(dec.last_attention_trace),44)
        self.assertEqual(len(observed['block']),37);self.assertEqual(len(observed['inner']),7)
        for value in observed['inner']:
            self.assertEqual(value['prefix'].end,3)
            self.assertTrue(torch.equal(value['before_ffn'][:,:3],value['first'][:,:3]))
        reentry = observed['reentry'][0]
        self.assertEqual(len(reentry['prefixes']),9)
        for i,prefix in reentry['prefixes'].items():
            self.assertEqual((prefix.layer,prefix.end),(i,3));self.assertEqual(prefix.key.shape[-2],3)
            self.assertTrue(prefix.key.requires_grad)
        for value in observed['main']:
            if value['outer'] == 2:
                self.assertEqual(value['bank'],'outer_g2');self.assertEqual(value['start'],3)
                self.assertIs(value['slot'].seed,reentry['prefixes'][value['layer']])
                self.assertEqual(value['output'].shape[1],6)
        recombined = observed['recombined'][0]
        self.assertTrue(torch.equal(recombined['output'][:,:3],reentry['first_prefix']))
        self.assertEqual(recombined['suffix'].shape[1],6)
        (out.last_hidden_state[:,6:]*torch.randn_like(out.last_hidden_state[:,6:])).sum().backward()
        for prefix in reentry['prefixes'].values():
            self.assertGreater(float(prefix.key.grad.norm()),0)
            self.assertGreater(float(prefix.value.grad.norm()),0)
        for value in observed['inner']:self.assertGreater(float(value['prefix'].value.grad.norm()),0)
        self.assertTrue(all(m.active_bank == 'primary' for m in dec.modules() if isinstance(m,adapters.MultiLoRALinear)))

    def test_causality_and_detached_prefix_counterexample(self):
        from eureka_hybrid_options_answer_oracle import forward as oracle
        dec = self.decoder().double().eval();perturb(dec)
        mask = torch.ones(1,8,dtype=torch.long)
        x = torch.randn(1,8,16,dtype=torch.float64)*.1
        a = dec(inputs_embeds=x,attention_mask=mask,options_start=2,answer_start=5).last_hidden_state
        changed = x.clone();changed[:,6:] += 9
        b = dec(inputs_embeds=changed,attention_mask=mask,options_start=2,answer_start=5).last_hidden_state
        torch.testing.assert_close(a[:,:6],b[:,:6],atol=0,rtol=0)
        # Dropping prefix autograd preserves values but changes learning paths.
        x = x.requires_grad_()
        attached = oracle(dec,x,2,5);g1 = torch.autograd.grad(attached[:,5:].sum(),x,retain_graph=True)[0]
        detached = oracle(dec,x,2,5,detach_prefix=True);g2 = torch.autograd.grad(detached[:,5:].sum(),x)[0]
        self.assertGreater(float((g1-g2).abs().max()),1e-5)

    def test_cache_rejects_wrong_layer_boundary_append_and_clears_bank_on_failure(self):
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import CaptureSlot,PrefixKV
        key = torch.randn(1,2,8,4,requires_grad=True)
        value = torch.randn_like(key,requires_grad=True)
        main = CaptureSlot(17,0,8,capture_end=5)
        main.update(key,value,17)
        prefix = main.captured
        self.assertEqual(prefix.key.shape[-2],5)
        self.assertNotEqual(prefix.key.data_ptr(),key.data_ptr())
        with self.assertRaises(ValueError):main.update(key,value,17)
        with self.assertRaises(ValueError):CaptureSlot(18,5,8,seed=prefix)
        with self.assertRaises(ValueError):CaptureSlot(17,6,8,seed=prefix)
        with self.assertRaises(ValueError):CaptureSlot(17,5,8)
        second = CaptureSlot(17,5,8,seed=prefix)
        suffix = key[:,:,:3]
        combined = second.update(suffix,value[:,:,:3],17)
        self.assertEqual(combined[0].shape[-2],8)
        self.assertTrue(torch.equal(prefix.key,key[:,:,:5]))
        with self.assertRaises(ValueError):second.update(suffix,value[:,:,:3],17)
        dec = self.decoder().eval()
        def fail(kind,parts):
            if kind == 'main' and parts['outer'] == 2:raise RuntimeError('injected outer failure')
        with self.assertRaisesRegex(RuntimeError,'injected'):
            dec(inputs_embeds=torch.randn(1,8,16,dtype=torch.bfloat16),attention_mask=torch.ones(1,8,dtype=torch.long),
                options_start=2,answer_start=5,observer=fail)
        self.assertTrue(all(m.active_bank == 'primary' for m in dec.modules() if isinstance(m,adapters.MultiLoRALinear)))
        self.assertTrue(all(not isinstance(v,(CaptureSlot,PrefixKV)) for v in dec.__dict__.values()))
        with self.assertRaises(RuntimeError):
            with adapters.lora_context(dec.layers[8].self_attn,'inner'):raise RuntimeError('injected inner failure')
        self.assertTrue(all(m.active_bank == 'primary' for m in dec.modules() if isinstance(m,adapters.MultiLoRALinear)))

    def test_answer_first_readout_changes_with_outer_and_same_forward_is_repeatable(self):
        from eureka_hybrid_options_answer_oracle import forward as oracle
        dec = self.decoder().double().eval();perturb(dec)
        x = torch.randn(1,8,16,dtype=torch.float64)*.1
        a = oracle(dec,x,2,5)
        old = oracle(dec,x,2,5,stale_answer=True)
        self.assertGreater(float((a[:,5]-old[:,5]).detach().abs().max()),1e-5)
        actual = dec(inputs_embeds=x,attention_mask=torch.ones(1,8,dtype=torch.long),options_start=2,answer_start=5).last_hidden_state
        again = dec(inputs_embeds=x,attention_mask=torch.ones(1,8,dtype=torch.long),options_start=2,answer_start=5).last_hidden_state
        self.assertTrue(torch.equal(actual,again))

    def test_outer_scope_expands_to_options_and_is_independent_of_loss_boundary(self):
        from eureka_hybrid_options_answer_oracle import forward as oracle
        dec = self.decoder().double().eval();perturb(dec)
        x = torch.randn(1,9,16,dtype=torch.float64)*.1
        mask = torch.ones(1,9,dtype=torch.long)
        seen = []
        def observer(kind,value):
            if kind == 'main' and value['outer'] == 2:
                seen.append((value['layer'],value['start'],value['input'].shape[1],value['slot'].seed.end))
        actual = dec(inputs_embeds=x,attention_mask=mask,options_start=2,answer_start=6,observer=observer).last_hidden_state
        expected = oracle(dec,x,2,6)
        old_scope = oracle(dec,x,2,6,answer_only=True)
        torch.testing.assert_close(actual,expected,atol=3e-6,rtol=3e-5)
        self.assertEqual(seen,[(i,2,7,2) for i in range(17,26)])
        # Positions2..5 represent Options/template before the answer readout;
        # these positions must now be part of the repeated core computation.
        self.assertGreater(float((actual[:,2:6]-old_scope[:,2:6]).detach().abs().max()),1e-5)
        another_loss_boundary = dec(inputs_embeds=x,attention_mask=mask,options_start=2,answer_start=7).last_hidden_state
        self.assertTrue(torch.equal(actual,another_loss_boundary))

    def test_same_parameter_values_and_recipe_as_old_answer_route(self):
        from eureka_hybrid_answer_fixture import tiny_bundle as old_bundle
        from eureka_s2_l9_15attn2_l18_26x2_answer import contract as old_contract
        old = old_bundle()[0];old_rng = torch.get_rng_state().clone()
        new = tiny_bundle()[0];new_rng = torch.get_rng_state().clone()
        a,b = old.state_dict(),new.state_dict()
        self.assertEqual(set(a),set(b))
        for name,value in a.items():self.assertTrue(torch.equal(value,b[name]),name)
        self.assertTrue(torch.equal(old_rng,new_rng))
        for name in set(contract.RECIPE)-{'route','hybrid'}:
            self.assertEqual(contract.RECIPE[name],old_contract.RECIPE[name],name)
        before,after = dict(old_contract.RECIPE['hybrid']),dict(contract.RECIPE['hybrid'])
        for name in ('outer_scope','prefix_exit','outer_boundary'):
            before.pop(name,None);after.pop(name,None)
        self.assertEqual(before,after)
        self.assertNotEqual(contract.ROUTE,old_contract.ROUTE)

    def test_boundary_metadata_not_label_regex_and_corruption_or_merged_dataset_rejected(self):
        from test_samsone_s2_data_prepare import s2_row
        proc = processor()
        row = s2_row('boundary')
        row['question'] = 'Does the speaker say a) or b) in the question?'
        row['input'] = row['question']+'  a) Car b) train c) bird d) rain'
        before = data.encode_record(row,proc)
        row['answer'],row['gold_choice'],row['gold_letter'],row['gold_option_index'] = 'b) train','train','b',1
        after = data.encode_record(row,proc)
        self.assertEqual(before['options_offset'],after['options_offset'])
        self.assertEqual(before['answer_readout_offset'],after['answer_readout_offset'])
        self.assertEqual(before['after_audio'],after['after_audio'])
        self.assertNotEqual(before['answer_ids'],after['answer_ids'])
        row['question'] = 'wrong original question'
        with self.assertRaises(ValueError):data.encode_record(row,proc)
        row['schema_version'] = 'merged_data'
        with self.assertRaises(ValueError):data.encode_record(row,proc)

    def test_actual2048_GQA_BF16_inner_outer_reentry_backward(self):
        from transformers import Qwen3Config,Qwen3ForCausalLM
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import CaptureSlot,causal_mask
        cfg = Qwen3Config(hidden_size=2048,intermediate_size=6144,num_hidden_layers=2,
            num_attention_heads=16,num_key_value_heads=8,head_dim=128,vocab_size=31,use_cache=False)
        cfg._attn_implementation = 'sdpa'
        native = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval().requires_grad_(False)
        original = list(native.parameters())
        ac = adapters.AdapterConfig()
        for i,layer in enumerate(native.model.layers):
            for parent,name in adapters.LORA_TARGETS:
                owner = getattr(layer,parent)
                wrapper = adapters.MultiLoRALinear(getattr(owner,name),ac)
                if i == 1:wrapper.add_bank('outer_g2',16,32.,.05)
                if i == 0 and parent == 'self_attn':wrapper.add_bank('inner',16,32.,.05)
                setattr(owner,name,wrapper)
        added = adapters.HybridAdapters(2048,ac,torch.device('cpu'))
        with torch.no_grad():
            for n,p in native.named_parameters():
                if n.endswith('.lora_b'):p.normal_(std=.001)
        inner,core = native.model.layers
        x = torch.randn(1,6,2048,dtype=torch.bfloat16)*.1
        pos = torch.arange(6)
        with model.autocast('cpu'):
            rope = native.model.rotary_emb(x,pos[None])
            def args(start,slot):
                return dict(attention_mask=causal_mask(6,start,x.device,x.dtype),position_ids=pos[None,start:],
                    position_embeddings=tuple(v[:,start:] for v in rope),past_key_values=slot,
                    cache_position=pos[start:],use_cache=slot is not None)
            first = CaptureSlot(0,0,6,capture_end=2)
            main,_ = inner.self_attn(inner.input_layernorm(x),**args(0,first))
            z = x+main
            second = CaptureSlot(0,2,6,seed=first.captured)
            with adapters.lora_context(inner.self_attn,'inner'):
                extra,_ = inner.self_attn(inner.input_layernorm(z[:,2:]),**args(2,second))
            repeated,_ = adapters.gated_attention(z[:,2:],extra,added.inner_gate_logits['8'])
            z = torch.cat((z[:,:2],repeated),1)
            h = z+inner.mlp(inner.post_attention_layernorm(z))
            u1 = h[:,2:]
            main = CaptureSlot(1,0,6,capture_end=2)
            y1 = core(h,**args(0,main))
            u2,_ = added.enter(u1,y1[:,2:])
            with adapters.lora_context(core,'outer_g2'):
                answer = core(u2,**args(2,CaptureSlot(1,2,6,seed=main.captured)))
            loss = (answer.float()*torch.randn_like(answer).float()).mean()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in original))
        for n,p in native.named_parameters():
            if p.requires_grad:
                self.assertEqual(p.grad.dtype,torch.float32)
                self.assertTrue(bool(torch.isfinite(p.grad).all()),n)
                self.assertGreater(float(p.grad.norm()),0,n)
        for p in (added.reentry.weight,added.norm.weight,added.beta_logits,added.step_embedding,added.inner_gate_logits['8']):
            self.assertIsNotNone(p.grad);self.assertTrue(bool(torch.isfinite(p.grad).all()))

    def test_BF16_complete_training_gradients_and_frozen_original_state(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        before = model.frozen_digest(wrapped)
        optimizer = preflight.build_optimizer(wrapped,contract.geometry(2))
        wrapped(batch).backward()
        self.assertGreater(model.gradient_audit(wrapped,detailed=True)['l2'],0)
        for n,p in wrapped.named_parameters():
            if n.endswith('.lora_a'):self.assertEqual(float(p.grad.norm()),0)
        optimizer.step()
        self.assertEqual(model.frozen_digest(wrapped),before)
        optimizer.zero_grad(set_to_none=True);wrapped(batch).backward()
        self.assertTrue(any(float(p.grad.norm()) > 0 for n,p in wrapped.named_parameters() if n.endswith('.lora_a')))
        wrapped.audit()

    def test_checkpoint_roundtrip_rejects_old_bank_gate_LR_or_frozen_corruption(self):
        bundle,batch,_,_ = self.batch();wrapped = bundle[0]
        geo = contract.geometry(2,1,1,1);c = dict(geometry=geo,recipe=contract.RECIPE)
        opt = preflight.build_optimizer(wrapped,geo)
        wrapped(batch).backward();opt.step()
        for g in opt.param_groups:g['lr'] = contract.lr_at(1,geo,g['lr_group'])
        saved = checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        path = self.folder/'complete.ckpt';checkpoint.save(path,saved)
        saved = torch.load(path,weights_only=True)
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,c),1)
        for kind in ('schema','route','gate','bank','frozen','lr','moment'):
            bad = copy.deepcopy(saved)
            if kind == 'schema':bad['schema_version'] = 3
            elif kind == 'route':bad['route'] = 'singlepass'
            elif kind == 'gate':bad['state_dict']['eureka.backbone.model.adapters.beta_logits'] = torch.zeros(1)
            elif kind == 'bank':bad['state_dict'].pop(next(k for k in bad['state_dict'] if '.banks.outer_g2.' in k))
            elif kind == 'frozen':bad['state_dict']['eureka.audio_moe_adaptor.w_gating.weight'].add_(1)
            elif kind == 'lr':bad['optimizer']['param_groups'][0]['lr'] = 9.
            else:bad['optimizer']['state'][0]['exp_avg'].fill_(float('nan'))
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
        self.assertEqual((g['global_batch_size'],g['steps_per_epoch'],g['total_steps'],g['warmup_steps']),(32,8526,17052,853))
        self.assertEqual(g['checkpoint_steps'],[4263,8526,12789,17052])
        self.assertEqual([contract.lr_at(i,g) for i in (0,852,17051)],[1e-6,1e-4,1e-5])
        from samsone356m_s2_singlepass_lora_baseline import contract as reference
        for step in range(g['total_steps']):
            self.assertEqual(contract.lr_at(step,g),reference.lr_at(step,g,'other'))
        for rows in (1,7,8,24,31,32,33,65):
            geo = contract.geometry(rows)
            got = [i for u in range(geo['steps_per_epoch']) for r in range(8)
                for micro in train.update_indices(list(range(rows)),u,r,geo) for i in micro]
            self.assertEqual(sorted(got),list(range(rows)))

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
if [[ " $* " == *"eureka_s2_l9_15attn2_l18_26x2_options_answer.preflight"* && "${MOCK_FAIL:-0}" == 1 ]]; then exit 7; fi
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
            'MOCK_ENTRY':str(contract.ROOT/'run_eureka_s2_l9_15attn2_l18_26x2_options_answer_8gpu_3090.sh'),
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
        for key,value in (('-p','pdgpu-3090'),('-g','8'),('-c','64'),('-m','256G'),('-n','1')):
            self.assertEqual(args[args.index(key)+1],value)
        self.assertEqual(shlex.split(args[args.index('--cmd')+1])[:2],['bash','eureka_s2_l9_15attn2_l18_26x2_options_answer/run.sh'])
        self.assertIn('conda:activate Eureka',log.read_text())
        env['MOCK_ENTRY'] = str(contract.PACKAGE/'run.sh')
        compute = run(str(self.folder/'fixture config.json'))
        self.assertEqual(compute.returncode,0,compute.stderr)
        launched = torchlog.read_bytes().decode().split('\0')[:-1]
        self.assertIn('--nproc_per_node=8',launched)
        self.assertIn('eureka_s2_l9_15attn2_l18_26x2_options_answer.train',launched)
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
                    cmd = [sys.executable,'-B',str(ROOT/'tests/eureka_hybrid_options_answer_cpu_worker.py'),str(path)]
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
            self.assertEqual(expected['optimizer']['param_groups'],actual['optimizer']['param_groups'])
            self.assertEqual(expected['scheduler'],actual['scheduler'])
            self.assertEqual(expected['cursor'],actual['cursor'])
            for a,b in zip(expected['random_state_by_rank'],actual['random_state_by_rank']):
                self.assertEqual(a['python'],b['python'])
                self.assertTrue(torch.equal(a['torch'],b['torch']))
                self.assertTrue(torch.equal(a['numpy'][1],b['numpy'][1]))
                self.assertEqual(a['numpy'][0],b['numpy'][0])
                self.assertEqual(a['numpy'][2:],b['numpy'][2:])
            LAST_RESUME_COMPARISONS.append(dict(resumed_step=stop,final_step=4,model_and_AdamW_equal=True,
                max_abs_error=0.,scheduler_and_cursor_equal=True,all_rank_RNG_equal=True))
