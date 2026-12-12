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
from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias import (contract, data, loss, model,
    checkpoint, preflight, train, inference)
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as parent_bundle
from test_samsone356m_option_logitnorm_calibration import row
from samsone356m_s2_training_fixture import training_fixture

ROOT=Path(__file__).resolve().parents[1]
TEMP=ROOT/'.cache/logitnorm_lora_r8_stepbias_tests'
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
            if '.lora_banks.' in name and name.endswith('.B'):p.normal_(0,.025)
        dec.step_biases['pass2'].copy_(torch.linspace(-.11,.13,dec.config.hidden_size))
        dec.step_biases['pass3'].copy_(torch.linspace(.17,-.09,dec.config.hidden_size))


def dense_reference(dec,x,mask,wrong_gate=False,wrong_exit=False):
    """Independent dense W+4BA layers; no adapter forward or mutable bank context."""
    from transformers.models.llama.modeling_llama import create_causal_mask
    from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.adapters import TARGETS
    native=[]
    for layer in dec.layers:
        branches=[]
        for bank in (None,'pass2','pass3'):
            copied=copy.deepcopy(layer)
            for name in TARGETS:
                value=copied.get_submodule(name)
                if hasattr(value,'lora_banks'):
                    dense=torch.nn.Linear(value.in_features,value.out_features,bias=value.bias is not None)
                    with torch.no_grad():
                        dense.weight.copy_(value.weight)
                        if bank is not None:
                            b=value.lora_banks[bank];dense.weight.add_(4*b.B@b.A)
                        if value.bias is not None:dense.bias.copy_(value.bias)
                    parent,attr=name.rsplit('.',1);setattr(copied.get_submodule(parent),attr,dense)
            branches.append(copied)
        native.append(branches)
    pos=torch.arange(x.shape[1]);ids=pos[None,:]
    causal=create_causal_mask(config=dec.config,input_embeds=x,attention_mask=mask,
        cache_position=pos,past_key_values=None,position_ids=ids)
    rope=dec.rotary_emb(x,ids)
    def block(h,i,branch):
        return native[i][branch](h,attention_mask=causal,position_ids=ids,
            cache_position=pos,past_key_value=None,position_embeddings=rope)
    h=x
    for i in range(13):h=block(h,i,0)
    anchors=[]
    for t in range(3):
        previous=h
        if t>0:h=h+dec.step_biases[f'pass{t+1}']
        residual=previous if wrong_gate else h
        for i in range(13,25):h=block(h,i,t)
        gate=torch.sigmoid(F.linear(torch.cat((h,residual),dim=-1),
            dec.shared_gate.linear.weight,dec.shared_gate.linear.bias))
        h=gate*h+(1-gate)*residual
        anchor=h
        if wrong_exit and t<2:anchor=anchor+dec.step_biases[f'pass{t+2}']
        anchors.append(anchor)
    results=[]
    for anchor in anchors:
        h=anchor
        for i in range(25,32):h=block(h,i,0)
        results.append(dec.norm(h))
    return results


class Adapters(unittest.TestCase):
    def test_zero_init_matches_current_parent_and_preserves_base_objects_RNG(self):
        from samsone356m_s2_multipass_option_logitnorm.model import TrainingModel as Parent
        native,_,_=parent_bundle(contract.DEFAULT_TEXT,wrap=False)
        before={n:id(p) for n,p in native.named_parameters()}
        baseline=Parent(copy.deepcopy(native));current=model.TrainingModel(native)
        after={n:id(p) for n,p in native.named_parameters()}
        self.assertTrue(all(after[n]==i for n,i in before.items()))
        dec=current.audio_lm.text_model.model.model
        pairs=[m for m in dec.modules() if hasattr(m,'lora_banks')]
        self.assertEqual(len(pairs),84)
        self.assertTrue(all(torch.count_nonzero(m.lora_banks[b].B)==0 for m in pairs for b in ('pass2','pass3')))
        self.assertTrue(all(torch.count_nonzero(p)==0 for p in dec.step_biases.values()))
        self.assertFalse(torch.equal(pairs[0].lora_banks['pass2'].A,pairs[0].lora_banks['pass3'].A))
        x=torch.randn(2,57,16);mask=torch.ones(2,57,dtype=torch.long)
        baseline.eval();current.eval()
        with torch.no_grad():
            old=baseline.audio_lm.text_model.model.model.three_exits(x,mask)
            new=dec.three_exits(x,mask)
        for a,b in zip(old,new):torch.testing.assert_close(a,b,rtol=0,atol=0)
        from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.adapters import install
        native,_,_=parent_bundle(contract.DEFAULT_TEXT,wrap=False)
        state=torch.get_rng_state().clone()
        install(list(native.text_model.model.model.layers)[13:25])
        torch.testing.assert_close(state,torch.get_rng_state(),rtol=0,atol=0)
        counts=current.audit()
        self.assertEqual(counts['step_bias'],32)
        # Tiny GQA K/V output8, MLP width32; these are not seven square16 projections.
        self.assertEqual(counts['lora'],24*8*((16+16)+(16+8)+(16+8)+(16+16)+3*(16+32)))

    def test_production_GQA_projection_shapes_scale_and_exact_added_count(self):
        from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.adapters import LoRABank,PassLoRALinear
        shapes=[(960,960),(960,320),(960,320),(960,960),(960,2560),(960,2560),(2560,960)]
        banks=[LoRABank(a,b,'meta') for a,b in shapes]
        per_pass=12*sum(p.numel() for bank in banks for p in bank.parameters())
        self.assertEqual(per_pass,1628160)
        self.assertEqual(per_pass*2+2*960,3258240)
        value=PassLoRALinear(torch.nn.Linear(960,320,bias=False))
        with torch.no_grad():value.lora_banks['pass2'].B.normal_(0,.01)
        x=torch.randn(2,3,960);value.active_bank='pass2'
        b=value.lora_banks['pass2']
        expected=F.linear(x,value.weight)+4*F.linear(F.linear(x,b.A),b.B)
        torch.testing.assert_close(value(x),expected,rtol=0,atol=0)
        value.active_bank=None

    def test_nonzero_dense_reference_exit_boundary_gate_residual_and_bank_trace(self):
        for backend in ('eager','sdpa'):
            wrapped,_,_=make_batch(backend=backend);wrapped.eval()
            dec=wrapped.audio_lm.text_model.model.model;nonzero_adapters(dec)
            x=torch.randn(1,56,16);mask=torch.ones(1,56,dtype=torch.long)
            with torch.no_grad():
                outputs=dec.three_exits(x,mask)
                expected=dense_reference(dec,x,mask)
                wrong=dense_reference(dec,x,mask,wrong_gate=True)
                contaminated=dense_reference(dec,x,mask,wrong_exit=True)
                for a,b in zip(outputs,expected):torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-6)
                self.assertGreater(float((outputs[1]-wrong[1]).abs().max()),.01)
                self.assertGreater(float((outputs[0]-contaminated[0]).abs().max()),.01)
                self.assertGreater(float((outputs[1]-contaminated[1]).abs().max()),.01)
                final=dec(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
                torch.testing.assert_close(final,outputs[2],rtol=0,atol=0)
            self.assertEqual(list(dec.last_adapter_trace),[(i,None) for i in range(13)]+
                [(i,b) for b in (None,'pass2','pass3') for i in range(13,25)]+[(i,None) for i in range(25,32)])

    def test_pass_isolation_exception_cleanup_and_later_bias_cannot_change_early_exit(self):
        from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.adapters import modules
        wrapped,_,_=make_batch();wrapped.eval();dec=wrapped.audio_lm.text_model.model.model
        nonzero_adapters(dec);x=torch.randn(1,55,16);mask=torch.ones(1,55,dtype=torch.long)
        with torch.no_grad():
            original=[v.clone() for v in dec.three_exits(x,mask)]
            dec.step_biases['pass3'].add_(torch.linspace(.4,-.4,16))
            dec.layers[13].self_attn.q_proj.lora_banks['pass3'].B.add_(.2)
            changed=dec.three_exits(x,mask)
            for t in (0,1):torch.testing.assert_close(original[t],changed[t],rtol=0,atol=0)
            self.assertGreater(float((original[2]-changed[2]).abs().max()),.01)
            dec.step_biases['pass2'].add_(torch.linspace(-.2,.2,16))
            later=dec.three_exits(x,mask)
            torch.testing.assert_close(original[0],later[0],rtol=0,atol=0)
            self.assertGreater(float((changed[1]-later[1]).abs().max()),.01)
        original_forward=dec.layers[15].forward
        def fail_pass3(*a,**kw):
            if dec.layers[15].self_attn.q_proj.active_bank=='pass3':raise RuntimeError('injected pass3')
            return original_forward(*a,**kw)
        with patch.object(dec.layers[15],'forward',side_effect=fail_pass3):
            with self.assertRaises(RuntimeError):dec.three_exits(x,mask)
            with self.assertRaises(RuntimeError):dec(inputs_embeds=x,attention_mask=mask,use_cache=False)
        self.assertTrue(all(m.active_bank is None for layer in list(dec.layers)[13:25] for m in modules(layer)))
        dec.three_exits(x,mask)

    def test_new_parameter_gradients_gate_LR_and_no_duplicate_optimizer_members(self):
        wrapped,batch,_=make_batch();wrapped.eval()
        opt=preflight.build_optimizer(wrapped,contract.geometry(272824))
        names={id(p):n for n,p in wrapped.named_parameters()}
        for group in opt.param_groups:
            for p in group['params']:
                if '.lora_banks.' in names[id(p)] or '.step_biases.' in names[id(p)]:
                    self.assertEqual(group['lr_group'],'gate')
                    self.assertEqual(group['lr'],2e-6)
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        first=wrapped(batch);loss.objective(first,2,int(first['text_tokens'])).backward()
        for name,p in wrapped.named_parameters():
            if '.lora_banks.' in name:
                self.assertIsNotNone(p.grad)
                if name.endswith('.A'):self.assertEqual(int(torch.count_nonzero(p.grad)),0)
                else:self.assertGreater(float(p.grad.norm()),0.)
            if '.step_biases.' in name:self.assertGreater(float(p.grad.norm()),0.)
        opt.step();opt.zero_grad(set_to_none=True)
        second=wrapped(batch);loss.objective(second,2,int(second['text_tokens'])).backward()
        self.assertGreater(sum(float(p.grad.norm()) for n,p in wrapped.named_parameters() if '.lora_banks.' in n and n.endswith('.A')),0.)

    def test_early_losses_have_no_direct_path_to_later_adapter_or_bias(self):
        wrapped,batch,_=make_batch();wrapped.eval();dec=wrapped.audio_lm.text_model.model.model
        nonzero_adapters(dec)
        x,mask,labels=wrapped.sequence(batch)
        positions,_=wrapped.targets(labels,mask)
        states=dec.three_exits(x,mask)
        rows=torch.arange(x.shape[0])
        # Inspect each exit's graph before stacking scalar statistics. Selecting
        # one element of a stack returns explicit zero gradients for other
        # connected branches, which is different from an absent direct path.
        losses=[]
        for h in states:
            z=wrapped.audio_lm.text_model.model.lm_head(h[rows,positions-1])
            normalized,_=loss.project(z,batch['option_token_ids'],batch['gold_option_mask'])
            losses.append(loss.full_gold_ce(normalized,batch['option_token_ids'],batch['gold_option_mask']).sum())
        p2=dec.layers[13].self_attn.q_proj.lora_banks['pass2'].B
        p3=dec.layers[13].self_attn.q_proj.lora_banks['pass3'].B
        e2,e3=dec.step_biases.values()
        first=torch.autograd.grad(losses[0],(p2,p3,e2,e3),allow_unused=True,retain_graph=True)
        self.assertEqual(first,(None,None,None,None))
        second=torch.autograd.grad(losses[1],(p2,p3,e2,e3),allow_unused=True,retain_graph=True)
        self.assertIsNotNone(second[0]);self.assertIsNotNone(second[2])
        self.assertIsNone(second[1]);self.assertIsNone(second[3])

    def test_parent_loss_recipe_and_initialization_unchanged(self):
        from samsone356m_s2_multipass_option_logitnorm import contract as original
        self.assertEqual(contract.LOSS_CONTRACT,original.LOSS_CONTRACT)
        for key,value in original.RECIPE.items():
            if key!='route':self.assertEqual(contract.RECIPE[key],value,key)
        for name in ('loss.py','train.py','data.py','options.py','initialization.py','released_state.py',
                     'preflight.py','checkpoint.py','inference.py','raw_generation.py','staging.py'):
            self.assertEqual((contract.PACKAGE/name).read_bytes(),(original.PACKAGE/name).read_bytes(),name)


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
        from transformers.models.llama.modeling_llama import LlamaModel
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder as Original
        for backend in ('eager','sdpa'):
            wrapped,batch,_=make_batch(backend=backend);wrapped.eval()
            lm=wrapped.audio_lm.text_model.model;dec=lm.model
            blocks=[];norms=[];gates=[];heads=[];anchors=[]
            hooks=[layer.register_forward_pre_hook(lambda _m,_v,i=i:blocks.append(i)) for i,layer in enumerate(dec.layers)]
            hooks += [dec.norm.register_forward_hook(lambda *_:norms.append(1)),
                dec.shared_gate.register_forward_hook(lambda *_:gates.append(1)),
                lm.lm_head.register_forward_pre_hook(lambda _m,v:heads.append(v[0].shape[0]))]
            terms=wrapped(batch)
            for h in hooks:h.remove()
            self.assertEqual(blocks,list(contract.SCHEDULE[:49])+list(range(25,32))*3)
            self.assertEqual(len(norms),3)
            self.assertEqual(len(gates),3)
            self.assertEqual(heads,[2,2,2+int(terms['text_tokens'])])
            n,u=int(terms['samples']),int(terms['text_tokens'])
            objective=loss.objective(terms,n,u)
            p=dec.layers[25].mlp.down_proj.weight
            components=[w*terms['letter_sums'][t]/n for t,w in enumerate(contract.LETTER_WEIGHTS)]+[terms['text_sum']/u]
            expected=sum(torch.autograd.grad(v,p,retain_graph=True)[0] for v in components)
            objective.backward()
            torch.testing.assert_close(p.grad,expected,rtol=3e-5,atol=1e-7)
            audit=model.gradient_audit(wrapped,detailed=True)
            self.assertTrue(all(v>0 for k,v in audit['roles'].items() if k!='lora_A'))
            self.assertIs(lm.lm_head.weight,wrapped.audio_lm.text_model.embedding_layer.weight)
            self.assertIsNone(lm.lm_head.weight.grad)
            optimizer=preflight.build_optimizer(wrapped,contract.geometry(9,world=2,micro=2,accumulation=2))
            self.assertEqual(len([id(p) for g in optimizer.param_groups for p in g['params']]),len({id(p) for g in optimizer.param_groups for p in g['params']}))
            with torch.no_grad():
                x,mask,labels=wrapped.sequence(batch);first,tail=wrapped.targets(labels,mask)
                states=dec.three_exits(x,mask)
                reference=copy.copy(dec);reference.__class__=Original
                raw=reference(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state
                torch.testing.assert_close(states[2],raw,rtol=2e-5,atol=2e-6)
                anchors=[]
                hook=reference.shared_gate.register_forward_hook(lambda _m,_v,out:anchors.append(out.clone()))
                reference(inputs_embeds=x,attention_mask=mask,use_cache=False);hook.remove()
                coda=copy.copy(dec);coda.__class__=LlamaModel;coda._modules=dict(dec._modules)
                coda.layers=torch.nn.ModuleList(list(dec.layers)[25:]);coda.config=copy.deepcopy(dec.config);coda.config.num_hidden_layers=7
                for t in range(3):
                    want=coda(inputs_embeds=anchors[t],attention_mask=mask,use_cache=False).last_hidden_state
                    torch.testing.assert_close(states[t],want,rtol=2e-5,atol=2e-6)
            with patch.object(loss,'project',side_effect=AssertionError('inference must never project')):
                with torch.no_grad():
                    raw_z=lm(inputs_embeds=x[:1,:70],attention_mask=mask[:1,:70],use_cache=False).logits
                self.assertEqual(raw_z.shape[-1],34111)
            probe=model.source_probe(wrapped,{k:{n:v[:1] for n,v in value.items()} if isinstance(value,dict) else value[:1] for k,value in batch.items()})
            self.assertEqual(probe['all_three_prefix_and_future_causality'],'PASS')


class Pipeline(unittest.TestCase):
    def test_actual_wrapper_CPU_failure_zero_vc_and_single_submission(self):
        bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrapper=contract.ROOT/'run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh'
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
            self.assertIn('samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/run.sh',args[-1])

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
        wrapper=contract.ROOT/'run_samsone356m_logitnorm_lora_r8_stepbias_8gpu_3090.sh'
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
            for key,value in (('schema_version',2),('schema_version',101),('route','old-route')):
                bad=dict(restored);bad[key]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            bad=copy.deepcopy(restored);bad['contract']['recipe']['loss']['radius']=2.3463
            with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            for key,value in (('rank',16),('alpha',16.0)):
                bad=copy.deepcopy(restored);bad['contract']['recipe']['adapters'][key]=value
                with self.assertRaises(ValueError):checkpoint.validate(bad,wrapped,opt,binding)
            for key in ('audio_lm.text_model.model.model.step_biases.pass3',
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
            worker=ROOT/'tests/samsone356m_logitnorm_lora_r8_stepbias_cpu_worker.py'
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
            self.assertTrue(all(abs(v['loss']-v['letter_loss']-v['text_loss'])<1e-10 for v in metrics))
            smoke=launch('smoke',smoke=2)
            report=json.loads((smoke/'training_report.json').read_text())
            self.assertEqual(report['status'],'PASS_SMOKE');self.assertFalse(report['formal_training_complete'])
            self.assertEqual(report['optimizer_steps'],2)


if __name__=='__main__':unittest.main()
