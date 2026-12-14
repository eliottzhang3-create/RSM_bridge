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
        self.temp = tempfile.TemporaryDirectory(prefix='eureka-audio-delta-two-CE-')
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
            outer_rank=2,outer_alpha=4.)
        return install(lm,ac)

    def test_production_inventory_and_primary_initialization_match_baseline(self):
        from eureka_audio.model import EurekaSDPA,EurekaAudioConfig
        with torch.device('meta'):
            full = model.TrainingModel(EurekaSDPA(EurekaAudioConfig.from_pretrained(REFERENCE,local_files_only=True)))
        counts = full.audit()
        self.assertEqual(counts['new_total'],30349312)
        self.assertEqual(adapters.expected_parameters(),dict(primary_lora=17432576,outer_lora=8716288,
            reentry_norm_step_beta=4200448))
        opt = preflight.build_optimizer(full,contract.geometry(272824))
        self.assertFalse({id(p) for g in opt.param_groups for p in g['params']}&full._original_parameter_ids)
        self.assertEqual([g['weight_decay'] for g in opt.param_groups],[.01,0.])
        from eureka_singlepass_lora_fixture import tiny_bundle as baseline
        original = baseline()[0];a_rng=torch.get_rng_state().clone()
        new=tiny_bundle()[0];b_rng=torch.get_rng_state().clone()
        self.assertTrue(torch.equal(a_rng,b_rng))
        self.assertEqual(model.primary_digest(new),__import__('eureka_s2_singlepass_lora_baseline.model',fromlist=['primary_digest']).primary_digest(original))

    def test_native_tokens_supervision_and_original_labels_unchanged(self):
        from eureka_s2_l9_15attn2_l18_26x2_answer.data import encode_record as old_encode
        from mizar_s3_data_prepare.io_utils import iter_rows
        bundle,batch,fixture,index=self.batch()
        for row in iter_rows(fixture.output/'train.json'):
            before=old_encode(row,bundle[1].processor);after=data.encode_record(row,bundle[1].processor)
            self.assertEqual(before,{k:after[k] for k in before})
            self.assertEqual(after['answer_ids'][0],after['option_token_ids'][row['gold_option_index']])
            self.assertTrue(after['gold_option_mask'][row['gold_option_index']])
        inputs=bundle[0].prepare_inputs(batch)
        self.assertTrue(torch.equal(inputs['audio_mask'],batch['token_type_ids'].eq(3)))
        audio=torch.where(inputs['audio_mask'][0])[0]
        self.assertFalse(bool(inputs['audio_mask'][0,audio[0]-1]))
        self.assertFalse(bool(inputs['audio_mask'][0,audio[-1]+1]))
        p=int(batch['answer_start']);self.assertTrue(bool((batch['labels'][:,:p+1]==-100).all()))
        self.assertEqual(int(batch['labels'][0,-1]),151645)
        with self.assertRaises(ValueError):data.collate([batch,batch])

    def test_independent_dense_two_exits_outputs_and_all_gradients(self):
        from eureka_hybrid_options_answer_oracle import forward as oracle
        for backend in ('eager','sdpa'):
            dec=self.decoder(backend).double().eval();perturb(dec)
            x=(torch.randn(1,9,16,dtype=torch.float64)*.1).requires_grad_()
            audio=torch.tensor([[False,False,True,True,True,False,False,False,False]])
            actual=dec.two_exits(x,torch.ones(1,9,dtype=torch.long),audio)
            expected=oracle(dec,x,audio)
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,atol=3e-6,rtol=4e-5)
            params=[x]+[p for p in dec.parameters() if p.requires_grad]
            weights=[torch.randn_like(v) for v in actual]
            g1=torch.autograd.grad(sum((a*w).sum() for a,w in zip(actual,weights)),params,retain_graph=True)
            g2=torch.autograd.grad(sum((a*w).sum() for a,w in zip(expected,weights)),params,retain_graph=True)
            for a,b in zip(g1,g2):torch.testing.assert_close(a,b,atol=8e-5,rtol=5e-4)
            detached=oracle(dec,x,audio,detach_audio=True)
            gd=torch.autograd.grad(sum((a*w).sum() for a,w in zip(detached,weights)),x)[0]
            self.assertGreater(float((g1[0]-gd).abs().max()),1e-5)
            wrong=oracle(dec,x,audio,wrong_delta=True)
            self.assertGreater(float((actual[1]-wrong[1]).detach().abs().max()),1e-4)

    def test_audio_only_readonly_KV_global_positions_and_two_exit_trajectory(self):
        dec=self.decoder().double().eval();perturb(dec)
        x=torch.randn(1,10,16,dtype=torch.float64)*.1
        audio=torch.tensor([[False,False,True,True,True,False,False,False,False,False]])
        query=torch.tensor([0,1,5,6,7,8,9]);events=[]
        def observe(kind,value):events.append((kind,value))
        out=dec.two_exits(x,torch.ones(1,10,dtype=torch.long),audio,observer=observe)
        self.assertEqual(dec.last_layer_trace,contract.BLOCK_SCHEDULE)
        self.assertEqual((len(dec.last_layer_trace),dec.last_final_norm_calls),(48,2))
        core=[v for k,v in events if k=='block' and 8<=v['layer']<22]
        self.assertEqual(len(core),28)
        first={v['layer']:v['slot'].captured for v in core if v['pass_index']==1}
        for v in core:
            slot=v['slot'];self.assertEqual(slot.calls,1)
            if v['pass_index']>1:
                self.assertTrue(torch.equal(v['queries'],query))
                self.assertIs(slot.seed,first[v['layer']])
                self.assertEqual(slot.seed.key.shape[-2],3)
                self.assertIsNotNone(slot.seed.key.grad_fn)
                self.assertEqual(v['bank'],('primary','pass2'))
        anchor=[v for k,v in events if k=='anchor']
        for a in anchor:self.assertTrue(torch.equal(a['output'][:,audio[0]],a['audio']))
        t2=dec(inputs_embeds=x,attention_mask=torch.ones(1,10,dtype=torch.long),audio_mask=audio).last_hidden_state
        torch.testing.assert_close(out[1],t2,atol=0,rtol=0)
        self.assertEqual((len(dec.last_layer_trace),dec.last_final_norm_calls),(42,1))
        self.assertTrue(all(m.active_bank=='primary' for m in dec.modules() if isinstance(m,adapters.MultiLoRALinear)))

    def test_causal_future_and_first_exit_native_primary(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import causal_mask
        dec=self.decoder().double().eval();perturb(dec)
        x=torch.randn(1,9,16,dtype=torch.float64);mask=torch.ones(1,9,dtype=torch.long)
        audio=torch.tensor([[False,True,True,False,False,False,False,False,False]])
        out=dec.two_exits(x,mask,audio)
        native=Qwen3Model.forward(dec,inputs_embeds=x,use_cache=False,
            attention_mask={'full_attention':causal_mask(9,0,x.device,x.dtype)}).last_hidden_state
        torch.testing.assert_close(out[0],native,atol=0,rtol=0)
        future=x.clone();future[:,7:]=torch.randn_like(future[:,7:])*20
        changed=dec.two_exits(future,mask,audio)
        for a,b in zip(out,changed):torch.testing.assert_close(a[:,:7],b[:,:7],atol=0,rtol=0)

    def test_AudioSlot_scatter_gradients_rejects_bad_sources_and_bank_cleanup(self):
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import AudioSlot,AudioKV
        a=torch.tensor([2,3]);q=torch.tensor([0,1,4,5]);allp=torch.arange(6)
        key=torch.randn(1,2,6,4,requires_grad=True);value=torch.randn_like(key,requires_grad=True)
        first=AudioSlot(8,6,a,allp,capture=True);first.update(key,value,8)
        seed=first.captured;snapshot=seed.key.clone()
        fresh=torch.randn(1,2,4,4,requires_grad=True)
        slot=AudioSlot(8,6,a,q,seed=seed)
        k,v=slot.update(fresh,fresh,8)
        self.assertTrue(torch.equal(k[:,:,a],key[:,:,a]));self.assertTrue(torch.equal(k[:,:,q],fresh))
        (k.sum()+v.sum()).backward()
        self.assertGreater(float(key.grad[:,:,a].abs().sum()),0)
        self.assertTrue(torch.equal(key.grad[:,:,q],torch.zeros_like(key.grad[:,:,q])))
        self.assertTrue(torch.equal(seed.key,snapshot))
        with self.assertRaises(ValueError):slot.update(fresh,fresh,8)
        with self.assertRaises(ValueError):AudioSlot(9,6,a,q,seed=seed)
        with self.assertRaises(ValueError):AudioSlot(8,6,a,torch.tensor([0,1,4,4]),seed=seed)
        dec=self.decoder()
        with self.assertRaises(RuntimeError):
            with adapters.lora_context(dec.layers[8],('primary','pass2')):raise RuntimeError('injected')
        self.assertTrue(all(m.active_bank=='primary' for m in dec.modules() if isinstance(m,adapters.MultiLoRALinear)))

    def test_ordinary_full_vocab_letter_CE_values_gradients_and_single_original_target(self):
        from torch.nn import functional as F
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.loss import letter_terms
        torch.manual_seed(1)
        logits=[torch.randn(2,contract.VOCAB,requires_grad=True) for _ in range(2)]
        ids=torch.tensor([[10,20,30,-1],[11,21,31,41]])
        # Row0 has duplicate correct option text: ordinary CE still uses the
        # exact original answer token10, never logsumexp of gold10 and gold30.
        gold=torch.tensor([[True,False,True,False],[False,True,False,False]])
        target=torch.tensor([10,21])
        before=[z.detach().clone() for z in logits]
        ce,metrics=letter_terms(logits,target,ids,gold)
        ref=torch.stack([(-z[torch.arange(2),target]+torch.logsumexp(z,-1)).sum() for z in logits])
        torch.testing.assert_close(ce,ref,atol=2e-6,rtol=2e-6)
        weights=torch.tensor([.2,.8])
        ga=torch.autograd.grad((ce*weights).sum(),logits,retain_graph=True)
        gb=torch.autograd.grad((ref*weights).sum(),logits)
        for a,b,z,snapshot in zip(ga,gb,logits,before):
            torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-5)
            self.assertTrue(torch.equal(z.detach(),snapshot))
            # A non-option vocabulary target still contributes denominator
            # gradient, proving this is not a candidate-only softmax.
            self.assertGreater(float(a[:,100].abs().sum()),0)
        self.assertEqual(metrics.shape,(2,4))
        low=[torch.zeros(2,contract.VOCAB,requires_grad=True) for _ in range(2)]
        zero,_=letter_terms(low,target,ids,gold)
        torch.testing.assert_close(zero,torch.full((2,),2*__import__('math').log(contract.VOCAB)))
        zero.sum().backward()
        self.assertTrue(all(bool(torch.isfinite(z.grad).all()) for z in low))
        with self.assertRaises(ValueError):letter_terms(logits,torch.tensor([20,21]),ids,gold)
        self.assertFalse(hasattr(contract,'RADIUS'))
        self.assertFalse(hasattr(contract,'NORM_THRESHOLD'))

    def test_additive_LoRA_dense_matrix_all_gradients_and_zero_extra_identity(self):
        from torch.nn import functional as F
        torch.manual_seed(24)
        base=torch.nn.Linear(7,5,bias=True).double().requires_grad_(False)
        cfg=adapters.AdapterConfig(primary_rank=2,primary_alpha=4.,outer_rank=2,outer_alpha=4.)
        wrapper=adapters.MultiLoRALinear(base,cfg).double()
        wrapper.add_bank('pass2',2,4.,.05);wrapper.double().eval()
        with torch.no_grad():
            wrapper.banks['primary'].lora_b.normal_(std=.1)
        x=torch.randn(4,7,dtype=torch.float64,requires_grad=True)
        with adapters.lora_context(wrapper,'primary'):first=wrapper(x)
        with adapters.lora_context(wrapper,('primary','pass2')):second=wrapper(x)
        torch.testing.assert_close(first,second,atol=0,rtol=0)
        with torch.no_grad():wrapper.banks['pass2'].lora_b.normal_(std=.1)
        with patch.object(base,'forward',wraps=base.forward) as base_call:
            with adapters.lora_context(wrapper,('primary','pass2')):actual=wrapper(x)
            self.assertEqual(base_call.call_count,1)
        weight=base.weight
        for bank in wrapper.banks.values():weight=weight+bank.scale*(bank.lora_b@bank.lora_a)
        expected=F.linear(x,weight,base.bias)
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-12)
        params=[x]+[p for p in wrapper.parameters() if p.requires_grad]
        ga=torch.autograd.grad(actual.square().sum(),params,retain_graph=True)
        gb=torch.autograd.grad(expected.square().sum(),params)
        for a,b in zip(ga,gb):torch.testing.assert_close(a,b,atol=1e-11,rtol=1e-11)
        self.assertIsNone(base.weight.grad);self.assertIsNone(base.bias.grad)
        self.assertEqual(wrapper.active_bank,'primary')
        with self.assertRaises(ValueError):
            with adapters.lora_context(wrapper,('primary','primary')):pass
        self.assertEqual(wrapper.active_bank,'primary')

    def test_split_objective_gradient_global_denominators_and_single_clip(self):
        # Explicit uneven lengths, inactive rank/micro; compare to a direct
        # global objective, without relying on production reduction helpers.
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.loss import objective
        p=torch.nn.Parameter(torch.tensor(1.3));weights=torch.tensor(contract.LETTER_WEIGHTS)
        terms=[dict(letter_sums=torch.stack([p*(j+i+1) for j in range(2)]),text_sum=p*p*u)
               for i,u in enumerate((2,5,3))]
        summed=sum(objective(t,3,10,world=1) for t in terms)
        direct=sum((t['letter_sums']*weights).sum() for t in terms)/3+sum(t['text_sum'] for t in terms)/10
        torch.testing.assert_close(torch.autograd.grad(summed,p,retain_graph=True)[0],torch.autograd.grad(direct,p)[0])
        dummy=objective(terms[0],3,10,world=2,real=False)
        self.assertEqual(float(dummy.detach()),0)
        # Run the actual optimizer_update reduction on a scalar fixture.
        class FakeDDP:
            def __init__(self):
                self.module=torch.nn.Linear(1,1,bias=False);self.module.weight.data.fill_(1.)
            def no_sync(self):
                from contextlib import nullcontext
                return nullcontext()
            def __call__(self,b):
                q=self.module.weight.sum()
                return dict(letter_sums=q*torch.tensor([1.,2.]),text_sum=q.square()*int(b['tokens']),
                    raw_metrics_sums=torch.zeros(2,4))
        ddp=FakeDDP();opt=torch.optim.SGD(ddp.module.parameters(),lr=.1)
        batches=[dict(labels=torch.tensor([[-100,10,11,151645]]),tokens=torch.tensor(2)),
                 dict(labels=torch.tensor([[-100,10,11,12,13,151645]]),tokens=torch.tensor(4))]
        from contextlib import nullcontext
        with patch.object(train.dist,'get_world_size',return_value=1),patch.object(train.dist,'all_reduce'), \
             patch.object(train,'collective',side_effect=lambda label,fn:fn()), \
             patch.object(train,'gradient_audit',side_effect=lambda m,**k:dict(l2=float(m.weight.grad.norm()))), \
             patch('torch.nn.utils.clip_grad_norm_',wraps=torch.nn.utils.clip_grad_norm_) as clip:
            value,audit=train.optimizer_update(ddp,batches,[True,True],opt,torch.device('cpu'))
        self.assertEqual(clip.call_count,1)
        self.assertAlmostEqual(float(ddp.module.weight.detach()),.9,places=6)
        self.assertAlmostEqual(value,float(torch.tensor([1.,2.])@weights)+1.,places=6)
        self.assertEqual(audit['loss_terms']['actual_remaining_answer_tokens'],6)

    def test_native_BF16_forward_full_backward_original_frozen_and_probe(self):
        bundle,batch,fixture,index=self.batch();wrapped=bundle[0]
        before=model.frozen_digest(wrapped)
        wrapped.eval();probe=model.source_probe(wrapped,batch)
        self.assertTrue(probe['T1_native_equal']);wrapped.train()
        opt=preflight.build_optimizer(wrapped,contract.geometry(33))
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.loss import objective
        for step in range(2):
            opt.zero_grad();terms=wrapped(batch)
            value=objective(terms,1,int(terms['text_tokens']));self.assertEqual(value.dtype,torch.float32)
            value.backward();model.gradient_audit(wrapped)
            for n,p in wrapped.named_parameters():
                if p.requires_grad:self.assertIsNotNone(p.grad,n)
                else:self.assertIsNone(p.grad,n)
            opt.step()
        self.assertEqual(before,model.frozen_digest(wrapped));wrapped.audit()

    def test_loss_readout_and_text_shift_match_independent_full_answer_CE(self):
        from torch.nn import functional as F
        bundle,batch,fixture,index=self.batch();wrapped=bundle[0].eval()
        head=wrapped.eureka.backbone.lm_head
        class FloatHead(torch.nn.Module):
            # Test-only head arithmetic prevents shape-dependent BF16 rounding
            # from obscuring an off-by-one supervision error.
            def __init__(self,weight):super().__init__();self.weight=weight
            def forward(self,x):
                with torch.autocast(x.device.type,enabled=False):return F.linear(x.float(),self.weight.float())
        wrapped.eureka.backbone.lm_head=FloatHead(head.weight)
        with torch.no_grad():
            # Match the production BF16 decoder/reentry arithmetic; only the
            # test head is forced to FP32 on both sides of this comparison.
            with model.autocast(batch['input_ids'].device):
                h=wrapped.eureka.backbone.model.two_exits(**wrapped.prepare_inputs(batch))
            got=wrapped(batch)
            labels=batch['labels'][0];first=int(torch.where(labels!=-100)[0][0])
            full=[wrapped.eureka.backbone.lm_head(x[:,first-1:-1])[0] for x in h]
            self.assertEqual(full[1].shape[0],int((labels!=-100).sum()))
            ces=[-z[0,labels[first]]+torch.logsumexp(z[0],0) for z in full]
            torch.testing.assert_close(got['letter_sums'],torch.stack(ces),atol=2e-6,rtol=2e-6)
            text=F.cross_entropy(full[1][1:],labels[first+1:],reduction='sum')
            torch.testing.assert_close(got['text_sum'],text,atol=2e-5,rtol=2e-6)
            self.assertEqual(int(got['text_tokens']),len(labels)-first-1)

    def test_first_exit_no_repeat_gradient_and_final_exit_trains_shared_primary(self):
        dec=self.decoder().double().eval();perturb(dec)
        x=torch.randn(1,8,16,dtype=torch.float64)*.1
        audio=torch.tensor([[False,True,True,False,False,False,False,False]])
        states=dec.two_exits(x,torch.ones(1,8,dtype=torch.long),audio)
        self.assertEqual(len(states),2)
        extras=[p for n,p in dec.named_parameters() if '.banks.pass2.' in n or '.adapters.' in n]
        grads=torch.autograd.grad(states[0].square().sum(),extras,allow_unused=True,retain_graph=True)
        self.assertTrue(all(g is None for g in grads))
        # Freeze first-pass activations and caches ONLY in this counterfactual
        # test. Isolate the direct second-pass path to prove primary is active.
        main={n:p for n,p in dec.layers[8].named_parameters() if '.banks.primary.' in n}
        h=torch.randn(1,3,16,dtype=torch.float64)
        layer=dec.layers[8]
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import causal_mask
        rope=dec.rotary_emb(h,torch.arange(3)[None])
        with adapters.lora_context(layer,('primary','pass2')):
            z=layer(h,attention_mask=causal_mask(3,0,h.device,h.dtype),position_ids=torch.arange(3)[None],
                cache_position=torch.arange(3),position_embeddings=rope)
        gp=torch.autograd.grad(z.square().sum(),list(main.values()))
        self.assertTrue(all(g is not None for g in gp))
        self.assertGreater(sum(float(g.abs().sum()) for g in gp),0)
        self.assertFalse(any('pass3' in n or 'gate3' in n for n in dec.state_dict()))

    def test_geometry_one_epoch_lr_and_exact_tail_coverage(self):
        g=contract.geometry(272824)
        self.assertEqual((g['epochs'],g['total_steps'],g['warmup_steps'],g['last_update_rows']),(1,8526,427,24))
        self.assertEqual(g['checkpoint_steps'],[4263,8526])
        self.assertEqual([contract.lr_at(i,g) for i in (0,426,8525)],[1e-6,1e-4,1e-5])
        for n in (1,7,8,24,31,32,33,65):
            geo=contract.geometry(n)
            got=[i for u in range(geo['steps_per_epoch']) for r in range(8)
                for micro in train.update_indices(list(range(n)),u,r,geo) for i in micro]
            self.assertEqual(sorted(got),list(range(n)))

    def test_actual2048_6144_16to8GQA_Audio_KV_BF16_two_pass_backward(self):
        from transformers import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer,Qwen3RotaryEmbedding
        from eureka_s2_l9_15attn2_l18_26x2_options_answer.decoder import AudioSlot,causal_mask
        cfg=Qwen3Config(hidden_size=2048,intermediate_size=6144,num_hidden_layers=28,
            num_attention_heads=16,num_key_value_heads=8,head_dim=128)
        cfg._attn_implementation='sdpa'
        layer=Qwen3DecoderLayer(cfg,layer_idx=8).to(torch.bfloat16).eval().requires_grad_(False)
        ac=adapters.AdapterConfig()
        for parent,name in adapters.LORA_TARGETS:
            owner=getattr(layer,parent);wrapper=adapters.MultiLoRALinear(getattr(owner,name),ac)
            for bank in ('pass2',):wrapper.add_bank(bank,16,32.,.05)
            setattr(owner,name,wrapper)
        reentry=adapters.HybridAdapters(2048,ac,torch.device('cpu'))
        x=torch.randn(1,6,2048,dtype=torch.bfloat16)
        pos=torch.arange(6);audio=torch.tensor([2,3]);query=torch.tensor([0,1,4,5])
        rotary=Qwen3RotaryEmbedding(cfg)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            rope=rotary(x,pos[None])
            slot=AudioSlot(8,6,audio,pos,capture=True)
            with adapters.lora_context(layer,'primary'):
                y=layer(x,attention_mask=causal_mask(6,0,x.device,x.dtype),position_ids=pos[None],
                    position_embeddings=rope,cache_position=pos,past_key_values=slot,use_cache=True)
            previous=x[:,query];current=y[:,query]
            outputs=[y]
            for bank in ('pass2',):
                u,_=reentry.enter(previous,current,bank);previous=u
                reuse=AudioSlot(8,6,audio,query,seed=slot.captured)
                with adapters.lora_context(layer,('primary',bank)):
                    current=layer(u,attention_mask=causal_mask(6,query,x.device,x.dtype),
                        position_ids=query[None],position_embeddings=tuple(v[:,query] for v in rope),
                        cache_position=query,past_key_values=reuse,use_cache=True)
                outputs.append(current)
            value=sum(h.float().square().mean() for h in outputs)
        value.backward()
        for n,p in list(layer.named_parameters())+list(reentry.named_parameters()):
            if p.requires_grad:
                self.assertIsNotNone(p.grad,n);self.assertTrue(bool(torch.isfinite(p.grad).all()),n)
                self.assertEqual(p.grad.dtype,torch.float32)
            else:self.assertIsNone(p.grad,n)

    def test_checkpoint_full_state_rejects_old_schema_and_bank_gate_loss(self):
        wrapped,instance,_=tiny_bundle();g=contract.geometry(65,2,1,2)
        opt=preflight.build_optimizer(wrapped,g)
        for p in wrapped.parameters():
            if p.requires_grad:p.grad=torch.ones_like(p)*.01
        opt.step()
        for group in opt.param_groups:group['lr']=contract.lr_at(1,g,group['lr_group'])
        c=dict(recipe=contract.RECIPE,geometry=g)
        saved=checkpoint.payload(wrapped,opt,c,1,[checkpoint.rng_state(torch.device('cpu'))]*2,model.frozen_digest(wrapped))
        self.assertEqual(checkpoint.validate(saved,wrapped,opt,c),1)
        path=self.folder/'saved.ckpt';checkpoint.save(path,saved)
        loaded=torch.load(path,weights_only=True);self.assertEqual(checkpoint.validate(loaded,wrapped,opt,c),1)
        for kind in ('schema5','schema6','rank','gate','loss','weights','missing','freeze'):
            bad=copy.deepcopy(saved)
            if kind=='schema5':bad['schema_version']=5
            if kind=='schema6':bad['schema_version']=6
            if kind=='rank':bad['adapter_config']['outer_rank']=8
            if kind=='gate':bad['adapter_config']['gate2_init']=0.
            if kind=='loss':bad['contract']['recipe']['loss']['name']='two_exit_LogitNorm'
            if kind=='weights':bad['contract']['recipe']['loss']['letter_weights']=[.5,.5]
            if kind=='missing':del bad['state_dict']['eureka.backbone.model.adapters.step_biases.pass2']
            if kind=='freeze':bad['state_dict']['eureka.backbone.model.norm.weight']+=1
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,c)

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
        self.assertIn('gpus=8',checked.stdout);self.assertIn('L9-22x2_audioKV',checked.stdout)
        self.assertIn('primary_plus_independent',checked.stdout);self.assertIn('weights.2_.8',checked.stdout)
        self.assertIn('ordinary_full_vocab_raw_CE',checked.stdout);self.assertNotIn('LogitNorm',checked.stdout)
        self.assertNotIn('logitnorm',checked.stdout)
        self.assertFalse(vclog.exists())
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
