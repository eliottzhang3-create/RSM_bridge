"""Actual differentiable losses/native32 forward, independent batching and resume."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import (contract, data, loss, model,
    checkpoint, preflight, train, inference)
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as parent_bundle
from test_samsone356m_option_logitnorm_calibration import row
from samsone356m_s2_training_fixture import training_fixture

ROOT=Path(__file__).resolve().parents[1]
TEMP=ROOT/'.cache/l14_28_delta_logitnorm_tests'
TEMP.mkdir(parents=True,exist_ok=True)


def tiny_bundle(text_dir, backend='sdpa'):
    native, instance, audit = parent_bundle(text_dir, attention=backend, wrap=False)
    return model.TrainingModel(native), instance, audit


def make_batch(texts=None, backend='sdpa'):
    wrapped, instance, audit = tiny_bundle(contract.DEFAULT_TEXT, backend)
    tokenizer = instance.model.text_model.tokenizer
    ds = data.text_dataset(tokenizer)
    rows = [data.encode_record(v, ds) for v in (texts or [row(), row(1, choices=['car','rain falling loudly nearby','voice','music'],gold=1)])]
    features = {'input_features':torch.ones(1,50,384)*.15}
    return wrapped, data.collate([(v,features) for v in rows],tokenizer), instance


def nonzero_adapters(dec):
    with torch.no_grad():
        for name,p in dec.named_parameters():
            if '.lora_banks.' in name and name.endswith('.B'):p.normal_(0,.02)
        dec.reentry.projection.weight.add_(torch.randn_like(dec.reentry.projection.weight)*.04)
        dec.reentry.norm.weight.copy_(torch.linspace(.7,1.3,dec.config.hidden_size))
        dec.reentry.beta_logits['pass2'].copy_(torch.linspace(-1.4,-.5,dec.config.hidden_size))
        dec.reentry.beta_logits['pass3'].copy_(torch.linspace(-2.4,-1.2,dec.config.hidden_size))
        dec.reentry.step_biases['pass2'].copy_(torch.linspace(-.11,.13,dec.config.hidden_size))
        dec.reentry.step_biases['pass3'].copy_(torch.linspace(.17,-.09,dec.config.hidden_size))


def dense_reference(dec,x,mask,wrong_residual=False,wrong_delta=False,wrong_order=False,wrong_exit=False,differentiable=False):
    """Independent dense W+2BA + explicit Linear/RMS/gate formula; no production enter."""
    from transformers.models.llama.modeling_llama import create_causal_mask
    from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.adapters import TARGETS
    native=[]
    class DenseProjection(torch.nn.Module):
        def __init__(self,source,bank):
            super().__init__();self.weight=source.weight;self.bias=source.bias
            self.bank=source.lora_banks[bank] if bank is not None and hasattr(source,'lora_banks') else None
        def forward(self,x):
            weight=self.weight if self.bank is None else self.weight+2*self.bank.B@self.bank.A
            return F.linear(x,weight,self.bias)
    for layer in dec.layers:
        branches=[]
        for bank in (None,'pass2','pass3'):
            copied=copy.deepcopy(layer)
            for name in TARGETS:
                value=copied.get_submodule(name)
                if differentiable:
                    parent,attr=name.rsplit('.',1)
                    setattr(copied.get_submodule(parent),attr,DenseProjection(layer.get_submodule(name),bank))
                    continue
                if hasattr(value,'lora_banks'):
                    dense=torch.nn.Linear(value.in_features,value.out_features,bias=value.bias is not None)
                    with torch.no_grad():
                        dense.weight.copy_(value.weight)
                        if bank is not None:
                            b=value.lora_banks[bank];dense.weight.add_(2*b.B@b.A)
                        if value.bias is not None:dense.bias.copy_(value.bias)
                    parent,attr=name.rsplit('.',1);setattr(copied.get_submodule(parent),attr,dense)
            branches.append(copied)
            if differentiable:
                copied.input_layernorm.weight=layer.input_layernorm.weight
                copied.post_attention_layernorm.weight=layer.post_attention_layernorm.weight
        native.append(branches)
    pos=torch.arange(x.shape[1]);ids=pos[None,:];valid=mask[:,:,None]
    causal=create_causal_mask(config=dec.config,input_embeds=x,attention_mask=mask,
        cache_position=pos,past_key_values=None,position_ids=ids)
    rope=dec.rotary_emb(x,ids)
    def block(h,i,branch):
        return native[i][branch](h,attention_mask=causal,position_ids=ids,
            cache_position=pos,past_key_value=None,position_embeddings=rope)*valid
    h=x*valid
    for i in range(13):h=block(h,i,0)
    u=h;anchors=[]
    def rms(d):return d*torch.rsqrt(d.square().mean(-1,keepdim=True)+1e-5)*dec.reentry.norm.weight
    for t in range(3):
        if t>0:
            bank=f'pass{t+1}'
            delta=h-u if not wrong_delta else h-anchors[0]
            normalized=rms(F.linear(delta,dec.reentry.projection.weight))
            if wrong_order:normalized=F.linear(rms(delta),dec.reentry.projection.weight)
            residual=h if wrong_residual else u
            u=(residual+torch.sigmoid(dec.reentry.beta_logits[bank])*normalized+dec.reentry.step_biases[bank])*valid
            h=u
        for i in range(13,28):h=block(h,i,t)
        anchors.append(h)
    results=[]
    for t,anchor in enumerate(anchors):
        h=anchor
        if wrong_exit and t<2:h=h+dec.reentry.step_biases[f'pass{t+2}']
        for i in range(28,32):h=block(h,i,0)
        results.append(dec.norm(h)*valid)
    return results


class Delta(unittest.TestCase):
    def test_initialization_scope_parameter_identity_and_single_pass_original_match(self):
        from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.adapters import PassLoRALinear
        native,_,_=parent_bundle(contract.DEFAULT_TEXT,wrap=False)
        pristine=copy.deepcopy(native.text_model.model)
        objects={n:id(p) for n,p in native.named_parameters()}
        rng=torch.get_rng_state().clone()
        wrapped=model.TrainingModel(native);wrapped.eval();dec=native.text_model.model.model
        torch.testing.assert_close(torch.get_rng_state(),rng,rtol=0,atol=0)
        self.assertTrue(all(id(dict(native.named_parameters())[n])==v for n,v in objects.items()))
        modules=[m for m in dec.modules() if isinstance(m,PassLoRALinear)]
        self.assertEqual(len(modules),105)
        self.assertTrue(all(torch.count_nonzero(m.lora_banks[b].B)==0 for m in modules for b in ('pass2','pass3')))
        self.assertFalse(torch.equal(modules[0].lora_banks['pass2'].A,modules[0].lora_banks['pass3'].A))
        torch.testing.assert_close(dec.reentry.projection.weight,torch.eye(16),rtol=0,atol=0)
        for b,v in (('pass2',-1.),('pass3',-2.)):
            torch.testing.assert_close(dec.reentry.beta_logits[b],torch.full((16,),v),rtol=0,atol=0)
            self.assertEqual(int(dec.reentry.step_biases[b].count_nonzero()),0)
        x=torch.randn(1,55,16);mask=torch.ones(1,55,dtype=torch.long)
        with torch.no_grad():
            states=dec.three_exits(x,mask)
            want=pristine.model(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
        torch.testing.assert_close(states[0],want,rtol=0,atol=0)
        counts=wrapped.audit()
        self.assertEqual(counts['reentry'],16*16+5*16)
        self.assertEqual(counts['lora'],30*8*((16+16)+(16+8)+(16+8)+(16+16)+3*(16+32)))
        self.assertEqual(counts['sep'],16)

    def test_FP64_formula_and_gradients_match_requested_reference_architecture(self):
        from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.adapters import DeltaReentry
        from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0.adapters import FullSequenceAdapters,AdapterConfig
        new=DeltaReentry(16).double();ref=FullSequenceAdapters(16,AdapterConfig()).double()
        with torch.no_grad():
            new.projection.weight.add_(torch.randn_like(new.projection.weight)*.1)
            new.norm.weight.copy_(torch.linspace(.5,1.4,16))
            ref.reentry.weight.copy_(new.projection.weight);ref.norm.weight.copy_(new.norm.weight)
            for t,b in enumerate(('pass2','pass3')):
                new.step_biases[b].normal_(0,.1)
                ref.step_embeddings[t,0,0].copy_(new.step_biases[b])
                ref.beta_logits[t,0,0].copy_(new.beta_logits[b])
        u=torch.randn(2,9,16,dtype=torch.float64,requires_grad=True)
        y=torch.randn_like(u,requires_grad=True);direction=torch.randn_like(u)
        for t,b in enumerate(('pass2','pass3')):
            actual=new.enter(u,y,b);want=ref.enter(u,y,t+2)
            torch.testing.assert_close(actual,want,rtol=0,atol=0)
            a=torch.autograd.grad((actual*direction).sum(),(u,y,new.projection.weight,new.norm.weight,new.beta_logits[b],new.step_biases[b]),retain_graph=True)
            r=torch.autograd.grad((want*direction).sum(),(u,y,ref.reentry.weight,ref.norm.weight,ref.beta_logits,ref.step_embeddings),retain_graph=True)
            for i in range(4):torch.testing.assert_close(a[i],r[i],rtol=1e-12,atol=1e-12)
            torch.testing.assert_close(a[4],r[4][t,0,0],rtol=1e-12,atol=1e-12)
            torch.testing.assert_close(a[5],r[5][t,0,0],rtol=1e-12,atol=1e-12)

    def test_nonzero_dense_reference_boundaries_wrong_formulas_and_all_trainable_gradients(self):
        for backend in ('eager','sdpa'):
            wrapped,_,_=make_batch(backend=backend);wrapped.eval();dec=wrapped.audio_lm.text_model.model.model
            nonzero_adapters(dec)
            x=torch.randn(1,16,16,requires_grad=True);mask=torch.ones(1,16,dtype=torch.long)
            mask[0,-3:]=0
            actual=dec.three_exits(x,mask)
            ref=dense_reference(dec,x,mask,differentiable=True)
            for a,b in zip(actual,ref):torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-6)
            weights=[torch.randn_like(v) for v in actual]
            targets=[x,*[p for p in dec.parameters() if p.requires_grad]]
            a=torch.autograd.grad(sum((v*w).sum() for v,w in zip(actual,weights)),targets,retain_graph=True)
            b=torch.autograd.grad(sum((v*w).sum() for v,w in zip(ref,weights)),targets,retain_graph=True)
            for left,right in zip(a,b):torch.testing.assert_close(left,right,rtol=2e-3,atol=2e-5)
            with torch.no_grad():
                for name in ('wrong_residual','wrong_delta','wrong_order','wrong_exit'):
                    bad=dense_reference(dec,x,mask,**{name:True})
                    self.assertGreater(max(float((v-b).abs().max()) for v,b in zip(actual,bad)),1e-4,name)
                single=dec(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
                torch.testing.assert_close(single,actual[2],rtol=0,atol=0)
                self.assertEqual(dec.last_layer_trace,contract.SCHEDULE)
                self.assertEqual(dec.last_gate_trace,(2,3))
                self.assertEqual(dec.last_adapter_trace,tuple([(i,None) for i in range(13)]+
                    [(i,b) for b in (None,'pass2','pass3') for i in range(13,28)]+[(i,None) for i in range(28,32)]))

    def test_later_gate_bias_bank_cannot_contaminate_early_exits_and_exception_cleanup(self):
        from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.adapters import modules
        wrapped,_,_=make_batch();wrapped.eval();dec=wrapped.audio_lm.text_model.model.model
        nonzero_adapters(dec);x=torch.randn(1,15,16);mask=torch.ones(1,15,dtype=torch.long)
        with torch.no_grad():
            old=[v.clone() for v in dec.three_exits(x,mask)]
            dec.reentry.step_biases['pass3'].add_(torch.linspace(-.5,.5,16))
            dec.reentry.beta_logits['pass3'].add_(1.)
            dec.layers[13].self_attn.q_proj.lora_banks['pass3'].B.add_(.1)
            new=dec.three_exits(x,mask)
            for t in (0,1):torch.testing.assert_close(old[t],new[t],rtol=0,atol=0)
            self.assertGreater(float((old[2]-new[2]).abs().max()),.01)
        fn=dec.layers[15].forward
        def fail(*a,**kw):
            if dec.layers[15].self_attn.q_proj.active_bank=='pass3':raise RuntimeError('pass3')
            return fn(*a,**kw)
        with patch.object(dec.layers[15],'forward',side_effect=fail):
            with self.assertRaises(RuntimeError):dec.three_exits(x,mask)
            with self.assertRaises(RuntimeError):dec(inputs_embeds=x,attention_mask=mask,use_cache=False)
        self.assertTrue(all(m.active_bank is None for layer in list(dec.layers)[13:28] for m in modules(layer)))
        dec.three_exits(x,mask)

    def test_gradient_roles_trainable_SEP_frozen_audio_tie_and_new_gate_LR(self):
        wrapped,batch,_=make_batch();wrapped.eval();dec=wrapped.audio_lm.text_model.model.model
        optimizer=preflight.build_optimizer(wrapped,contract.geometry(272824))
        names={id(p):n for n,p in wrapped.named_parameters()}
        for group in optimizer.param_groups:
            for p in group['params']:
                name=names[id(p)]
                if '.reentry.' in name or '.lora_banks.' in name:self.assertEqual(group['lr_group'],'gate')
                if name=='audio_lm.sep_token':self.assertEqual(group['lr_group'],'other')
        ids=[id(p) for g in optimizer.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        original_frozen=model.frozen_digest(wrapped)
        terms=wrapped(batch);loss.objective(terms,2,int(terms['text_tokens'])).backward()
        details=model.gradient_audit(wrapped,True)
        self.assertTrue(all(v>0 for k,v in details['roles'].items() if k!='lora_A'))
        self.assertEqual(details['roles']['lora_A'],0.)
        train.clip_gradients(wrapped);optimizer.step();optimizer.zero_grad(set_to_none=True)
        terms=wrapped(batch);loss.objective(terms,2,int(terms['text_tokens'])).backward()
        self.assertGreater(sum(float(p.grad.norm()) for n,p in wrapped.named_parameters() if '.lora_banks.' in n and n.endswith('.A')),0.)
        self.assertEqual(original_frozen,model.frozen_digest(wrapped))
        self.assertTrue(wrapped.audio_lm.sep_token.requires_grad)
        self.assertFalse(wrapped.audio_lm.text_model.embedding_layer.weight.requires_grad)
        self.assertTrue(all(p.grad is None for p in wrapped.audio_lm.audio_encoder.parameters()))

    def test_production_shapes_parameter_count_loss_data_and_geometry_unchanged(self):
        from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.adapters import LoRABank,DeltaReentry
        from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias import contract as old
        self.assertEqual(contract.LOSS_CONTRACT,old.LOSS_CONTRACT)
        self.assertEqual(contract.geometry(272824),old.geometry(272824))
        for name in ('loss.py','data.py','options.py','initialization.py','released_state.py','preflight.py','checkpoint.py','raw_generation.py','staging.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(old.PACKAGE/name).read_bytes())
        shapes=[(960,960),(960,320),(960,320),(960,960),(960,2560),(960,2560),(2560,960)]
        banks=[LoRABank(a,b,'meta') for a,b in shapes]
        count=30*sum(p.numel() for bank in banks for p in bank.parameters())
        reentry=DeltaReentry(960)
        self.assertEqual(count,4070400)
        self.assertEqual(sum(p.numel() for p in reentry.parameters()),926400)
        self.assertEqual(count+sum(p.numel() for p in reentry.parameters()),4996800)
        self.assertEqual(len(contract.SCHEDULE),62)

    def test_early_losses_have_no_direct_gradient_to_later_reentry_or_LoRA(self):
        wrapped,batch,_=make_batch();wrapped.eval();dec=wrapped.audio_lm.text_model.model.model
        nonzero_adapters(dec)
        x,mask,labels=wrapped.sequence(batch);first,_=wrapped.targets(labels,mask)
        states=dec.three_exits(x,mask);rows=torch.arange(x.shape[0]);values=[]
        for state in states:
            z=wrapped.audio_lm.text_model.model.lm_head(state[rows,first-1])
            z,_=loss.project(z,batch['option_token_ids'],batch['gold_option_mask'])
            values.append(loss.full_gold_ce(z,batch['option_token_ids'],batch['gold_option_mask']).sum())
        params=(dec.reentry.projection.weight,dec.reentry.beta_logits['pass2'],dec.reentry.beta_logits['pass3'],
            dec.layers[13].self_attn.q_proj.lora_banks['pass2'].B,
            dec.layers[13].self_attn.q_proj.lora_banks['pass3'].B)
        first_grad=torch.autograd.grad(values[0],params,allow_unused=True,retain_graph=True)
        self.assertEqual(first_grad,(None,)*len(params))
        second=torch.autograd.grad(values[1],params,allow_unused=True,retain_graph=True)
        for i in (0,1,3):self.assertIsNotNone(second[i])
        for i in (2,4):self.assertIsNone(second[i])


class Clipping(unittest.TestCase):
    def test_standard_global_norm_across_parameter_groups_and_nonfinite_rejection(self):
        toy=torch.nn.Module();toy.a=torch.nn.Parameter(torch.tensor(0.));toy.b=torch.nn.Parameter(torch.tensor(0.))
        toy.a.grad=torch.tensor(3.);toy.b.grad=torch.tensor(4.)
        report=train.clip_gradients(toy)
        self.assertEqual(report['before'],5.)
        self.assertTrue(report['clipped'])
        torch.testing.assert_close(toy.a.grad,torch.tensor(3/(5+1e-6)),rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(toy.b.grad,torch.tensor(4/(5+1e-6)),rtol=1e-6,atol=1e-7)
        self.assertLessEqual(report['after'],1.00001)
        toy.a.grad=torch.tensor(.1);toy.b.grad=torch.tensor(.2)
        report=train.clip_gradients(toy);self.assertFalse(report['clipped'])
        self.assertEqual(float(toy.a.grad),float(torch.tensor(.1)))
        toy.a.grad=torch.tensor(float('nan'))
        with self.assertRaises(RuntimeError):train.clip_gradients(toy)

    def test_optimizer_clips_once_after_entire_GA_with_two_global_denominators(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__();self.a=torch.nn.Parameter(torch.tensor(1.));self.b=torch.nn.Parameter(torch.tensor(2.))
            def forward(self,batch):
                c=batch['coefficient']
                return dict(letter_sums=self.a*c*torch.tensor([1.,2.,3.]),text_sum=self.b*c*2,
                    raw_metrics_sums=torch.zeros(3,5),ratio_sums=torch.zeros(2),ratio_counts=torch.zeros(2))
        class Wrapper(torch.nn.Module):
            def __init__(self):super().__init__();self.module=Toy()
            def forward(self,b):return self.module(b)
            def no_sync(self):return contextlib.nullcontext()
        wrapped=Wrapper();m=wrapped.module
        opt=torch.optim.SGD([{'params':[m.a],'lr':.1},{'params':[m.b],'lr':.2}],lr=.1)
        batches=[dict(response_mask_batch=torch.tensor([[0,1,1],[0,1,1]]),coefficient=torch.tensor(1.)),
                 dict(response_mask_batch=torch.tensor([[0,1,1,1,1]]),coefficient=torch.tensor(3.))]
        norm_fn=torch.nn.utils.clip_grad_norm_
        with patch.object(train,'collective',side_effect=lambda label,fn:fn()),patch.object(train.dist,'all_reduce'), \
             patch.object(train.dist,'get_world_size',return_value=1),patch('torch.nn.utils.clip_grad_norm_',wraps=norm_fn) as clipping:
            value,audit,split=train.optimizer_update(wrapped,batches,[True,True],opt,torch.device('cpu'))
        # Actual denominators N3/U5, independent of microbatch and group count.
        ga=(.07+2*.29+3*.64)*4/3;gb=8/5;norm=math.sqrt(ga*ga+gb*gb)
        coefficient=1/(norm+1e-6)
        torch.testing.assert_close(m.a,torch.tensor(1-.1*ga*coefficient),rtol=1e-6,atol=1e-7)
        torch.testing.assert_close(m.b,torch.tensor(2-.2*gb*coefficient),rtol=1e-6,atol=1e-7)
        self.assertEqual(clipping.call_count,1)
        self.assertAlmostEqual(audit['l2'],norm,places=5)
        self.assertTrue(audit['clipping']['clipped'])
        self.assertEqual((split['actual_samples'],split['actual_remaining_tokens']),(3,5))


class Mathematics(unittest.TestCase):
    def test_full_vocab_projection_mean_nonoptions_gold_set_and_radial_gradient(self):
        torch.manual_seed(3)
        z=torch.randn(3,34111,requires_grad=True)
        ids=torch.tensor([[4,7,19,23],[2,6,-1,-1],[9,11,13,-1]])
        gold=torch.tensor([[1,0,0,0],[1,1,0,0],[0,1,1,0]],dtype=torch.bool)
        rebuilt, stats=loss.project(z,ids,gold)
        value=loss.full_gold_ce(rebuilt,ids,gold).sum()
        value.backward()
        for i in range(3):
            index=ids[i][ids[i]>=0]
            outside=torch.ones(34111,dtype=torch.bool);outside[index]=False
            torch.testing.assert_close(rebuilt[i,outside],z[i,outside],rtol=0,atol=0)
            torch.testing.assert_close(rebuilt[i,index].mean(),z[i,index].mean(),atol=3e-7,rtol=1e-6)
            self.assertAlmostEqual(float((rebuilt[i,index]-rebuilt[i,index].mean()).norm().detach()),3.5195,places=5)
            x=z[i,index].detach()-z[i,index].detach().mean()
            self.assertLess(abs(float(torch.dot(x,z.grad[i,index]))),2e-6)
            expected=-torch.logsumexp(F.log_softmax(rebuilt[i],0)[ids[i][gold[i]]],0)
            torch.testing.assert_close(expected,loss.full_gold_ce(rebuilt[i:i+1],ids[i:i+1],gold[i:i+1])[0])
            self.assertGreater(float(z.grad[i,outside].sum()),0.)
            self.assertLess(float(z.grad[i,index].sum()),0.)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(contract.TAU,1/3.5195)
        floor=math.log1p(3*math.exp(-contract.RADIUS*math.sqrt(4/3)))
        self.assertAlmostEqual(floor,.05025775699668274)

    def test_zero_and_small_norm_identity_has_finite_complete_gradient(self):
        for amplitude in (0.,1e-6):
            z=torch.zeros(1,34111,requires_grad=True)
            with torch.no_grad():z[0,3]=amplitude;z[0,5]=-amplitude
            ids=torch.tensor([[3,5]]);gold=torch.tensor([[True,False]])
            rebuilt, stats=loss.project(z,ids,gold)
            self.assertTrue(stats['below'].item())
            torch.testing.assert_close(rebuilt,z,rtol=0,atol=0)
            loss.full_gold_ce(rebuilt,ids,gold).sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
        with self.assertRaises(ValueError):loss.project(z,torch.tensor([[3,3]]),gold)
        boundary=torch.zeros(1,34111,requires_grad=True)
        with torch.no_grad():boundary[0,:4]=torch.tensor([-5e-5,-5e-5,5e-5,5e-5])
        rebuilt,stats=loss.project(boundary,torch.tensor([[0,1,2,3]]),torch.tensor([[True,False,False,False]]))
        self.assertTrue(stats['below'].item())
        torch.testing.assert_close(rebuilt,boundary,rtol=0,atol=0)

    def test_global_denominators_are_distinct_and_not_microbatch_means(self):
        p=torch.tensor(1.7,requires_grad=True)
        windows=[dict(letter_sums=p*torch.tensor([2.,3.,5.]),text_sum=7*p),
                 dict(letter_sums=p*torch.tensor([11.,13.,17.]),text_sum=19*p)]
        value=sum(loss.objective(v,3,10) for v in windows)
        expected=p*((.07*13+.29*16+.64*22)/3+26/10)
        torch.testing.assert_close(value,expected)
        torch.testing.assert_close(torch.autograd.grad(value,p)[0],torch.autograd.grad(expected,p)[0])
        wrong=sum((v['letter_sums']*torch.tensor(contract.LETTER_WEIGHTS)).sum()/2+v['text_sum']/2 for v in windows)
        self.assertGreater(abs(float((wrong-value).detach())),1.)
        self.assertEqual(float(loss.objective(windows[0],3,10,world=2,real=False).detach()),0.)


class Native(unittest.TestCase):
    def test_real_native_BPE_masks_EOS_multigold_and_no_ASCII_collision(self):
        tok=data.native_tokenizer(contract.DEFAULT_TEXT);ds=data.text_dataset(tok)
        from samsone356m_s2_l14_25x3_concat_gate.data import encode_record as old_encode,text_dataset as old_ds
        for r in (row(),row(choices=['CAR','car','voice','music'],gold=1),row(choices=['café','cafe','voice','music'])):
            got=data.encode_record(r,ds);old=old_encode(r,old_ds(tok))
            self.assertEqual((got['pre'],got['post'],got['response']),(old['pre'],old['post'],old['response']))
            self.assertEqual(got['remaining_answer_tokens'],sum(got['response'])-1)
            self.assertEqual(got['post'][-1],0)
        self.assertEqual(data.encode_record(row(choices=['CAR','car','voice','music']),ds)['gold_option_mask'],[True,True,False,False])
        self.assertEqual(data.encode_record(row(choices=['café','cafe','voice','music']),ds)['gold_option_mask'],[True,False,False,False])
        wrapped,batch,_=make_batch()
        with torch.no_grad():
            x,mask,labels=wrapped.sequence(batch)
        first,tail=wrapped.targets(labels,mask)
        for i in range(2):
            self.assertFalse(tail[i,first[i]])
            self.assertTrue(tail[i,int(mask[i].sum())-1])
            self.assertEqual(int(tail[i].sum()),int(batch['response_mask_batch'][i].sum())-1)
            self.assertFalse(tail[i,int(mask[i].sum()):].any())

    def test_actual_three_codas_70blocks_losses_gradients_and_raw_inference(self):
        for backend in ('eager','sdpa'):
            wrapped,batch,_=make_batch(backend=backend);wrapped.eval()
            lm=wrapped.audio_lm.text_model.model;dec=lm.model
            blocks=[];norms=[];heads=[];reentries=[]
            hooks=[layer.register_forward_pre_hook(lambda _m,_v,i=i:blocks.append(i)) for i,layer in enumerate(dec.layers)]
            hooks += [dec.norm.register_forward_hook(lambda *_:norms.append(1)),
                dec.reentry.projection.register_forward_hook(lambda *_:reentries.append(1)),
                lm.lm_head.register_forward_pre_hook(lambda _m,v:heads.append(v[0].shape[0]))]
            terms=wrapped(batch)
            for h in hooks:h.remove()
            self.assertEqual(blocks,list(range(13))+list(range(13,28))*3+list(range(28,32))*3)
            self.assertEqual((len(norms),len(reentries)),(3,2))
            self.assertEqual(heads,[2,2,2+int(terms['text_tokens'])])
            n,u=int(terms['samples']),int(terms['text_tokens'])
            objective=loss.objective(terms,n,u)
            p=dec.layers[28].mlp.down_proj.weight
            components=[w*terms['letter_sums'][t]/n for t,w in enumerate(contract.LETTER_WEIGHTS)]+[terms['text_sum']/u]
            expected=sum(torch.autograd.grad(v,p,retain_graph=True)[0] for v in components)
            objective.backward()
            torch.testing.assert_close(p.grad,expected,rtol=3e-5,atol=1e-7)
            audit=model.gradient_audit(wrapped,detailed=True)
            self.assertTrue(all(v>0 for k,v in audit['roles'].items() if k!='lora_A'))
            self.assertGreater(float(wrapped.audio_lm.sep_token.grad.norm()),0.)
            self.assertIs(lm.lm_head.weight,wrapped.audio_lm.text_model.embedding_layer.weight)
            self.assertIsNone(lm.lm_head.weight.grad)
            self.assertTrue(all(p.grad is None for p in wrapped.audio_lm.audio_encoder.parameters()))
            optimizer=preflight.build_optimizer(wrapped,contract.geometry(9,world=2,micro=2,accumulation=2))
            self.assertEqual(len([id(p) for g in optimizer.param_groups for p in g['params']]),len({id(p) for g in optimizer.param_groups for p in g['params']}))
            with torch.no_grad():
                x,mask,_=wrapped.sequence(batch)
                states=dec.three_exits(x,mask)
                raw=dec(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
                torch.testing.assert_close(states[2],raw,rtol=0,atol=0)
                self.assertEqual(len(dec.last_layer_trace),62)
            with patch.object(loss,'project',side_effect=AssertionError('inference must never project')):
                with torch.no_grad():raw_z=lm(inputs_embeds=x[:1,:70],attention_mask=mask[:1,:70],use_cache=False).logits
                self.assertEqual(raw_z.shape[-1],34111)
            one={k:{n:v[:1] for n,v in value.items()} if isinstance(value,dict) else value[:1] for k,value in batch.items()}
            probe=model.source_probe(wrapped,one)
            self.assertEqual(probe['all_three_prefix_and_future_causality'],'PASS')


class Pipeline(unittest.TestCase):
    def test_actual_wrapper_CPU_failure_zero_vc_and_single_submission(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=contract.ROOT/'run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh'
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp);conda=folder/'conda/etc/profile.d';conda.mkdir(parents=True)
            # Explicit shell interfaces only: no model/data admission is faked
            # in production. This tests the actual wrapper's sequencing/quoting.
            (conda/'conda.sh').write_text('''conda() { return 0; }
python() { printf '%s\\n' "$@" > "$LN_FIXTURE_PYTHON"; return "$LN_FIXTURE_CPU_EXIT"; }
vc() { printf '%s\\n' "$@" >> "$LN_FIXTURE_VC"; }
''',encoding='utf8',newline='\n')
            env={**os.environ,'RSMOL_CONDA_BASE':str(folder/'conda').replace('\\','/'),
                'LN_FIXTURE_PYTHON':str(folder/'python.args').replace('\\','/'),
                'LN_FIXTURE_VC':str(folder/'vc.args').replace('\\','/'),'LN_FIXTURE_CPU_EXIT':'7'}
            base=[bash,str(wrapper),'--output-dir',str(folder/'out with spaces')]
            failed=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(failed.returncode,7,failed.stderr)
            self.assertFalse((folder/'vc.args').exists())
            env['LN_FIXTURE_CPU_EXIT']='0'
            only=subprocess.run([*base,'--preflight-only'],env=env,capture_output=True,text=True)
            self.assertEqual(only.returncode,0,only.stderr);self.assertFalse((folder/'vc.args').exists())
            done=subprocess.run(base,env=env,capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            args=(folder/'vc.args').read_text().splitlines()
            self.assertEqual(args.count('submit'),1)
            for key,value in (('-p','pdgpu-3090'),('-g','8'),('-c','64'),('-m','256G'),('-n','1')):
                self.assertEqual(args[args.index(key)+1],value)
            self.assertIn('samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8/run.sh',args[-1])

    def test_preflight_JSON_binding_and_fixed_release_guard(self):
        import hashlib
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                fixture=training_fixture(folder/'fixture',rows=9)
                index=data.build_index(fixture.output,contract.DEFAULT_TEXT,folder/'cache')
            initial=folder/'fixture.ckpt';initial.write_bytes(b'explicit_model_construction_interface_fixture')
            sha=hashlib.sha256(initial.read_bytes()).hexdigest()
            args=preflight.options().parse_args(['--checkpoint',str(initial),'--data-dir',str(fixture.output),
                '--output-root',str(folder/'formal'),'--index-cache-root',str(folder/'cache'),
                '--text-model-dir',contract.DEFAULT_TEXT,'--config-output',str(folder/'config.json')])
            wrapped,instance,audit=tiny_bundle(contract.DEFAULT_TEXT)
            audit.update(checkpoint_sha256=sha,text_config={'id2label':{0:'a',1:'b'}},text_model_dir=Path(contract.DEFAULT_TEXT))
            with patch.object(data,'build_index',return_value=index),patch.object(model,'build',return_value=(wrapped,instance,audit)), \
                 patch.object(preflight,'RELEASED_SHA256',sha),contextlib.redirect_stdout(io.StringIO()):
                config=preflight.prepare(args)
            saved=contract.load_sealed(args.config_output)
            self.assertEqual(saved['contract'],config['contract'])
            self.assertEqual(saved['model_audit']['text_config']['id2label'],{'0':'a','1':'b'})
            self.assertEqual(saved['contract']['recipe']['loss']['radius'],3.5195)
            with patch.object(data,'build_index',return_value=index),patch.object(model,'build',return_value=(wrapped,instance,audit)),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError,'released checkpoint'):preflight.prepare(args)

    def test_Bash_preview_resources_smoke_isolation_and_syntax(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=contract.ROOT/'run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh'
        for args in ([],['--smoke-updates','2']):
            done=subprocess.run([bash,str(wrapper),'--check-args',*args],capture_output=True,text=True)
            self.assertEqual(done.returncode,0,done.stderr)
            for value in ('queue=pdgpu-3090','cpus=64','memory=256G','gpus=8','GBS64 micro2 GA4','R3.5195'):
                self.assertIn(value,done.stdout)
            self.assertIn('/smoke_' if args else '/formal_',done.stdout)
        for p in (wrapper,contract.PACKAGE/'run.sh'):
            self.assertEqual(subprocess.run([bash,'-n',str(p)],capture_output=True).returncode,0)
        self.assertEqual(contract.geometry(272824)['total_steps'],12789)
        self.assertEqual(contract.geometry(272824)['warmup_steps'],640)

    def test_real_sealed_index_and_complete_checkpoint_rejection(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            root=Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                fixture=training_fixture(root/'fixture',rows=9)
                index=data.build_index(fixture.output,contract.DEFAULT_TEXT,root/'cache')
            seal=data.verify_index(index);self.assertEqual(seal['rows'],9)
            records=data.Records(index)
            self.assertTrue(all('gold_option_mask' in records[i] for i in range(9)));records.close()
            wrapped,batch,_=make_batch();wrapped.eval()
            g=contract.geometry(9,world=2,micro=2,accumulation=2)
            opt=preflight.build_optimizer(wrapped,g)
            terms=wrapped(batch);loss.objective(terms,2,int(terms['text_tokens'])).backward();opt.step()
            for group in opt.param_groups:group['lr']=contract.lr_at(1,g,group['lr_group'])
            binding=dict(recipe=contract.RECIPE,geometry=g,execution=dict(kind='formal',smoke_updates=None))
            frozen=model.frozen_digest(wrapped)
            saved=checkpoint.payload(wrapped,opt,binding,1,[checkpoint.rng_state(torch.device('cpu'))]*2,frozen)
            self.assertEqual(checkpoint.validate(saved,wrapped,opt,binding),1)
            path=root/'model--step-1.ckpt';checkpoint.save(path,saved)
            restored=torch.load(path,weights_only=True)
            self.assertEqual(checkpoint.validate(restored,wrapped,opt,binding),1)
            for key,value in (('schema_version',2),('schema_version',101),('schema_version',102),('route','old-route')):
                bad=dict(restored);bad[key]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            bad=copy.deepcopy(restored);bad['contract']['recipe']['loss']['radius']=2.3463
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            for key,value in (('rank',16),('alpha',32.0)):
                bad=copy.deepcopy(restored);bad['contract']['recipe']['adapters'][key]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            for key,value in (('gate_logits_init',[0.,-2.]),('projection_init','zero'),('exits','after_reentry')):
                bad=copy.deepcopy(restored);bad['contract']['recipe']['adapters']['reentry'][key]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            bad=copy.deepcopy(restored);bad['contract']['recipe']['gradient_clipping']['max_grad_norm']=2.0
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            for key in ('audio_lm.text_model.model.model.reentry.step_biases.pass3',
                        'audio_lm.text_model.model.model.reentry.projection.weight',
                        'audio_lm.text_model.model.model.reentry.beta_logits.pass2',
                        'audio_lm.text_model.model.model.layers.13.self_attn.q_proj.lora_banks.pass2.B'):
                bad=copy.deepcopy(restored);del bad['state_dict'][key]
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            # Restore loader accepts actual production geometry only.
            with self.assertRaises(ValueError):inference.restore(wrapped,restored)

    def test_new_formal_schema_restores_raw_T3_and_HF_generation_without_projection(self):
        wrapped,batch,_=make_batch();wrapped.eval()
        g=contract.geometry(9)
        opt=preflight.build_optimizer(wrapped,g)
        terms=wrapped(batch);loss.objective(terms,2,int(terms['text_tokens'])).backward();opt.step()
        for group in opt.param_groups:group['lr']=contract.lr_at(1,g,group['lr_group'])
        binding=dict(recipe=contract.RECIPE,geometry=g,execution=dict(kind='formal',smoke_updates=None))
        saved=checkpoint.payload(wrapped,opt,binding,1,[checkpoint.rng_state(torch.device('cpu'))]*8,model.frozen_digest(wrapped))
        with torch.no_grad():
            x,mask,_=wrapped.sequence(batch)
            want=wrapped.audio_lm.text_model.model(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
            history=x[:1,:65];manual=[]
            original=wrapped.audio_lm.text_model.model
            for _ in range(2):
                z=original(inputs_embeds=history,attention_mask=torch.ones(history.shape[:2],dtype=torch.long),use_cache=False).logits[:,-1]
                token=z.argmax(-1);manual.append(token)
                if int(token[0])==0:break
                history=torch.cat((history,original.get_input_embeddings()(token[:,None])),dim=1)
        fresh,_,_=tiny_bundle(contract.DEFAULT_TEXT)
        native=inference.restore(fresh,saved)
        self.assertFalse(any(p.requires_grad for p in native.parameters()))
        self.assertFalse(native.text_model.model.generation_config.use_cache)
        with patch.object(loss,'project',side_effect=AssertionError('raw inference entered training loss')):
            with torch.inference_mode():
                actual=native.text_model.model(inputs_embeds=x,attention_mask=mask,use_cache=False).logits
                ids=native.text_model.model.generate(inputs_embeds=x[:1,:65],attention_mask=mask[:1,:65],
                    max_new_tokens=2,do_sample=False,use_cache=False)
        torch.testing.assert_close(actual,want,rtol=0,atol=0)
        torch.testing.assert_close(ids,torch.stack(manual,dim=1),rtol=0,atol=0)
        bad=copy.deepcopy(saved);bad['contract']['execution']=dict(kind='smoke',smoke_updates=1)
        with self.assertRaises(ValueError):inference.restore(fresh,bad)

    def test_real_Gloo_global_update_tail_and_full_training_resume(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as temp:
            folder=Path(temp)
            with contextlib.redirect_stdout(io.StringIO()):
                f=training_fixture(folder/'fixture',rows=9)
                index=data.build_index(f.output,contract.DEFAULT_TEXT,folder/'cache')
            seal=data.verify_index(index)
            g=contract.geometry(9,world=2,micro=2,accumulation=2)
            binding=dict(recipe=contract.RECIPE,geometry=g,code=contract.code_identity(),index_seal=seal['seal_sha256'],
                dataset_seal=seal['binding']['dataset_seal'],execution=dict(kind='formal',smoke_updates=None))
            config=dict(contract=binding,index_dir=str(index),data_dir=str(f.output),text_model_dir=contract.DEFAULT_TEXT,
                resume_checkpoint=None,resume_step=0,loader_workers=1,stage_workers=1)
            worker=ROOT/'tests/samsone356m_l14_28_delta_logitnorm_cpu_worker.py'
            def launch(name,stop=None,resume=None,smoke=None):
                c=copy.deepcopy(config);c['output_root']=str(folder/name)
                if resume is not None:c.update(resume_checkpoint=str(resume),resume_step=int(resume.stem.rsplit('-',1)[1]))
                if smoke:c['contract']['execution']=dict(kind='smoke',smoke_updates=smoke)
                path=folder/(name+'.json');path.write_text(json.dumps(c),encoding='utf8')
                command=[sys.executable,'-B',str(worker),str(path)]
                if stop:command.append(str(stop))
                store=(folder/(name+('-resume' if resume else '')+'.store')).as_uri()
                processes=[subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                    env={**os.environ,'LN_TEST_STORE':store,'LN_TEST_RANK':str(rank),'USE_LIBUV':'0'}) for rank in range(2)]
                try:
                    outputs=[p.communicate(timeout=240)[0] for p in processes]
                    for p,output in zip(processes,outputs):self.assertEqual(p.returncode,0,output[-11000:])
                finally:
                    for p in processes:
                        if p.poll() is None:p.terminate();p.wait(timeout=20)
                return folder/name/'formal'
            full=launch('full');partial=launch('resume',stop=1)
            final=launch('resume',resume=partial/'checkpoints/model--step-1.ckpt')
            a=torch.load(full/'checkpoints/model--step-6.ckpt',weights_only=True)
            b=torch.load(final/'checkpoints/model--step-6.ckpt',weights_only=True)
            for name,value in a['state_dict'].items():torch.testing.assert_close(value,b['state_dict'][name],rtol=1e-5,atol=2e-6)
            for key,states in a['optimizer']['state'].items():
                for name,value in states.items():torch.testing.assert_close(value,b['optimizer']['state'][key][name],rtol=2e-5,atol=2e-6)
            metrics=[json.loads(v) for v in (final/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([v['actual_samples'] for v in metrics],[8,1,8,1,8,1])
            self.assertTrue(all(v['actual_remaining_tokens']>v['actual_samples'] for v in metrics))
            self.assertTrue(all(v['gradient_l2_after_clip']<=1.00001 and v['max_grad_norm']==1.0 for v in metrics))
            self.assertTrue(all(abs(v['loss']-v['letter_loss']-v['text_loss'])<1e-10 for v in metrics))
            smoke=launch('smoke',smoke=2)
            report=json.loads((smoke/'training_report.json').read_text())
            self.assertEqual(report['status'],'PASS_SMOKE');self.assertFalse(report['formal_training_complete'])
            self.assertEqual(report['optimizer_steps'],2)


if __name__=='__main__':unittest.main()
