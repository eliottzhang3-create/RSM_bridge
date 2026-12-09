"""Nested audio-prefix and answer-only attention, independent math and exact DDP resume."""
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
from torch.nn import functional as F
from samsone356m_dual_prefix_attn2_fixture import tiny_bundle, tokenizer_files
from samsone356m_s2_training_fixture import training_fixture
from samsone356m_s2_l18_28x2_attn2_dual_prefix import adapters, checkpoint, contract, data, model, preflight, recurrent, train, staging
ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


def literal_reference(decoder, inputs, attention, p, detach_outer=False, wrong_layer_prefix=False, detach_inner=False):
    """Independent effective matrices, explicit softmax, nested KV and residuals."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    pos = (attention.long().cumsum(-1)-1).clamp_min(0)
    cos,sin = decoder.rotary_emb(inputs,pos)
    width,batch=inputs.shape[1],inputs.shape[0]
    visible=torch.tensor([[[bool(attention[b,k]) and k<=q if bool(attention[b,q]) else k==q
        for k in range(width)] for q in range(width)] for b in range(batch)],device=inputs.device)
    selected={7,8,9,10,11,12,13,14,15,16,28,29,30}
    audio,full_prefix={},{}
    def norm(module,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+module.variance_epsilon)*module.weight
    def project(module,x,bank):
        weight=module.banks[bank]
        return F.linear(x,module.base.weight,module.base.bias)+F.linear(F.linear(x,weight.lora_a),weight.lora_b)*weight.scale
    def att(i,x,bank,start,prefix=None):
        layer=decoder.layers[i];m=layer.self_attn;d=m.head_dim;length=x.shape[1]
        z=norm(layer.input_layernorm,x)
        q=project(m.q_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        k=project(m.k_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        v=project(m.v_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,cos[:,start:],sin[:,start:])
        if prefix is not None:k,v=torch.cat((prefix[0],k),-2),torch.cat((prefix[1],v),-2)
        kv=k,v
        k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        v=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
        prob=((q@k.transpose(-1,-2))*d**-.5).masked_fill(~visible[:,None,start:],float('-inf')).softmax(-1)
        return project(m.o_proj,(prob@v).transpose(1,2).reshape_as(x),bank),kv
    def block(i,x,g=1,start=0):
        bank='primary' if g==1 else 'outer_g2'
        out,kv=att(i,x,bank,start,audio.get(i) if g==2 else None)
        z=(x+out)*attention[:,start:,None]
        if g==1 and 17<=i<28:
            audio[i]=tuple(v[:,:,:52] for v in kv)
            if detach_outer:audio[i]=tuple(v.detach() for v in audio[i])
        if i in selected:
            boundary=p if i>=28 else 52
            prefix=tuple(v[:,:,:boundary] for v in kv)
            full_prefix[i]=prefix
            if wrong_layer_prefix and i in (29,30):prefix=full_prefix[i-1]
            if detach_inner:prefix=tuple(v.detach() for v in prefix)
            extra,_=att(i,z[:,boundary-start:],'inner',boundary,prefix)
            gate=decoder.adapters.inner_gate_logits[f'layer{i}_g{g}'].sigmoid()
            updated=(z[:,boundary-start:]+gate*extra)*attention[:,boundary:,None]
            z=torch.cat((z[:,:boundary-start],updated),1)
        layer=decoder.layers[i];u=norm(layer.post_attention_layernorm,z);m=layer.mlp
        return (z+project(m.down_proj,F.silu(project(m.gate_proj,u,bank))*project(m.up_proj,u,bank),bank))*attention[:,start:,None]
    h=inputs*attention[:,:,None]
    for i in range(17):h=block(i,h)
    u1=h[:,52:]
    for i in range(17,28):h=block(i,h)
    audio_exit,y1=h[:,:52],h[:,52:]
    a=decoder.adapters;projected=F.linear(y1-u1,a.reentry.weight)
    normed=projected*torch.rsqrt(projected.square().mean(-1,keepdim=True)+1e-5)*a.norm.weight
    text=(u1+a.beta_logits[0].sigmoid()*normed+a.step_embeddings[0])*attention[:,52:,None]
    for i in range(17,28):text=block(i,text,2,52)
    h=torch.cat((audio_exit,text),1)
    for i in range(28,32):h=block(i,h)
    return norm(decoder.norm,h)*attention[:,:,None]


class HybridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='samsone-dual-prefix-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.tokens = self.folder/'tokenizer'
        tokenizer_files(self.tokens)

    def batch(self, attention='sdpa'):
        f = training_fixture(self.folder/'data', 2)
        index = data.build_index(f.output, self.tokens, self.folder/'cache')
        records = data.Records(index)
        self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.tokens, attention=attention)
        dataset = data.AudioDataset(records, instance)
        return wrapped, data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)

    @staticmethod
    def perturb(wrapped):
        with torch.no_grad():
            for n, p in wrapped.named_parameters():
                if n.endswith('.lora_b'):
                    p.normal_(std=.01)
            a = wrapped.audio_lm.text_model.model.model.adapters
            a.beta_logits.normal_(std=.3)
            a.reentry.weight.normal_(std=.01)
            a.step_embeddings.normal_(std=.01)

    @staticmethod
    def inputs(decoder):
        torch.manual_seed(112)
        x = torch.randn(2,62,decoder.config.hidden_size,requires_grad=True)
        mask = torch.ones(2,62,dtype=torch.long)
        mask[0,52:54]=0
        mask[0,61:]=0
        return x,mask,58

    def test_production_meta_inventory_frozen_identity_and_optimizer_groups(self):
        with torch.device('meta'):wrapped,_,_=tiny_bundle(self.tokens,width=960,production=True)
        self.assertEqual(wrapped.audit()['trainable_total'],14563200)
        self.assertEqual(adapters.expected_parameters(),dict(primary_lora=8683520,outer_lora=2984960,
            inner_lora=665600,reentry_norm_step_beta=924480,inner_gates=12480))
        d=wrapped.audio_lm.text_model.model.model
        self.assertEqual(len(d.adapters.inner_gate_logits),13)
        self.assertEqual(contract.INNER_LAYERS, (*range(7,17),28,29,30))
        self.assertEqual(contract.LATE_LAYERS, (28,29,30))
        self.assertFalse(set(contract.INNER_LAYERS).intersection(range(17,28)))
        self.assertEqual(len(contract.BLOCK_SCHEDULE),43);self.assertEqual(len(contract.ATTENTION_SCHEDULE),56)
        opt=preflight.build_optimizer(wrapped,contract.geometry(272824))
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertFalse(set(ids)&wrapped._frozen_original_parameter_ids)
        self.assertTrue(wrapped._projector_parameter_ids.issubset(set(ids)))
        self.assertEqual([g['weight_decay'] for g in opt.param_groups],[.01,0.,.01,0.])
        for i,layer in enumerate(d.layers):
            for parent,name in adapters.LORA_TARGETS:
                expected={'primary'}
                if 17<=i<28:expected.add('outer_g2')
                if parent=='self_attn' and i in contract.INNER_LAYERS:
                    expected.add('inner')
                self.assertEqual(set(getattr(getattr(layer,parent),name).banks),expected)


    def test_data_native_colon_space_split_preserves_all_original_tokens_and_labels(self):
        from samsone356m_s2_l18_28x3_delta_reentry_sigmoid0 import data as source_data
        f=training_fixture(self.folder/'data',2)
        with patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no audit decoding')):
            index=data.build_index(f.output,self.tokens,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        codec=data.text_dataset(data.native_tokenizer(self.tokens))
        for i in range(len(records)):
            r=records[i];original=source_data.encode_record(f.rows[i],codec)
            for field in ('pre','post','response'):self.assertEqual(r[field],original[field])
            self.assertEqual(r['context']+r['answer_segment'],r['post'])
            self.assertEqual(r['answer_response'][0],0)
            self.assertEqual(r['answer_response'][1:],[1]*(len(r['answer_response'])-1))
            original_space=codec.tokenizer(' ')['input_ids'][0]
            self.assertEqual(r['answer_segment'][0],codec.reverse_map[original_space])
            self.assertEqual(r['post'][-1],0);self.assertEqual(r['post'].count(0),1)
        bad=copy.deepcopy(f.rows[0]);bad['question']='invalid schema'
        with self.assertRaises(ValueError):data.encode_record(bad,codec)
        self.assertEqual(index,data.build_index(f.output,self.tokens,self.folder/'cache'))


    def test_three_segment_padding_batch_vs_single_and_predictor_labels_positions(self):
        wrapped,batch=self.batch();wrapped.eval();self.perturb(wrapped)
        args=wrapped.prepare_inputs(batch);labels=args.pop('labels');p=args['answer_prefix_length']
        self.assertTrue(torch.equal(args['attention_mask'][:,:52],torch.ones(2,52,dtype=torch.long)))
        d=wrapped.audio_lm.text_model.model.model
        with torch.no_grad():
            full=d(**args).last_hidden_state
            for i in range(2):
                valid=args['attention_mask'][i].bool()
                c,n=int(batch['context_lengths'][i]),int(batch['answer_lengths'][i])
                single=d(inputs_embeds=args['inputs_embeds'][i:i+1,valid],
                    attention_mask=torch.ones(1,52+c+n,dtype=torch.long),answer_prefix_length=52+c).last_hidden_state
                torch.testing.assert_close(full[i,valid],single[0],rtol=5e-5,atol=5e-6)
                target=batch['answer_ids'][i,batch['answer_response'][i].bool()]
                self.assertTrue(torch.equal(labels[i,labels[i]!=-100],target))
                self.assertEqual(labels[i,p],-100);self.assertNotEqual(labels[i,p+1],-100)
                self.assertEqual(args['position_ids'][i,valid].tolist(),list(range(52+c+n)))
                # First and second answer predictions must equal no-future-
                # answer prefix recomputation, including the existing space.
                for end in (p+1,p+2):
                    prefix=d(inputs_embeds=args['inputs_embeds'][i:i+1,:end],
                        attention_mask=args['attention_mask'][i:i+1,:end],
                        answer_prefix_length=p).last_hidden_state
                    head=wrapped.audio_lm.text_model.model.lm_head
                    got=head(prefix[:,-1]);want=head(full[i:i+1,end-1])
                    torch.testing.assert_close(got,want,rtol=5e-5,atol=5e-6)
                    self.assertEqual(int(got.argmax(-1)),int(want.argmax(-1)))


    def test_identity_beta_half_reentry_inner_gates_and_frozen_audio_exit(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval()
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);seen={};blocks={}
        def observe(k,v):
            if k=='outer_reentry':seen.update(v)
            if k=='recombined':seen['recombined']=v
            if k=='block':blocks[v['layer'],v['outer']]=v['output']
        with torch.no_grad():
            got=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p,observer=observe).last_hidden_state
            want=literal_reference(d,x,mask,p)
        torch.testing.assert_close(got,want,rtol=4e-5,atol=4e-6)
        delta=seen['y1']-seen['u1']
        expected=(seen['u1']+.5*delta*torch.rsqrt(delta.square().mean(-1,keepdim=True)+1e-5))*mask[:,52:,None]
        torch.testing.assert_close(seen['u2'],expected)
        self.assertTrue(torch.equal(d.adapters.reentry.weight,torch.eye(d.config.hidden_size)))
        self.assertEqual(d.adapters.beta_logits.shape,(1,1,1,d.config.hidden_size))
        for gate in d.adapters.inner_gate_logits.values():
            self.assertTrue(torch.equal(gate,torch.full_like(gate,-2.)))
        torch.testing.assert_close(seen['recombined'][:,:52],seen['audio_exit'],rtol=0.,atol=0.)
        torch.testing.assert_close(seen['recombined'][:,52:],blocks[27,2],rtol=0.,atol=0.)


    def test_independent_literal_attention_recurrence_and_all_gradients(self):
        for backend in ('eager', 'sdpa'):
            wrapped, _, _ = tiny_bundle(self.tokens, attention=backend)
            wrapped.eval(); self.perturb(wrapped)
            d = wrapped.audio_lm.text_model.model.model
            independent = copy.deepcopy(d)
            x, mask, p = self.inputs(d); other = x.detach().clone().requires_grad_(True)
            got = d(inputs_embeds=x, attention_mask=mask, answer_prefix_length=p).last_hidden_state
            expected = literal_reference(independent, other, mask, p)
            torch.testing.assert_close(got, expected, rtol=3e-5, atol=3e-6)
            weight = torch.sin(torch.arange(got.numel())).reshape_as(got)
            (got*weight).sum().backward(); (expected*weight).sum().backward()
            torch.testing.assert_close(x.grad, other.grad, rtol=3e-4, atol=1e-5)
            refs = dict(independent.named_parameters())
            for name, param in d.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, name)
                    torch.testing.assert_close(param.grad, refs[name].grad, rtol=3e-3, atol=2e-5, msg=name)

    def test_56_attention_43_ffn_13_gates_disjoint_regions_original_positions(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);calls=[];ffns=[];norms=[];slots=[]
        positions=(mask.cumsum(-1)-1).clamp_min(0)
        def observe(k,v):
            if k=='attention':
                i,g,r=v['layer'],v['outer'],v['repeat'];calls.append((i,g,r));slots.append(v['cache'])
                self.assertEqual(v['input'].shape[1],62-v['start'])
                self.assertEqual(v['cache'].combined[0].shape[-2],62)
        def watch(m,a,kw):
            start=int(kw['cache_position'][0])
            self.assertTrue(torch.equal(kw['position_ids'],positions[:,start:]))
            self.assertEqual(kw['attention_mask'].shape,(2,1,62-start,62))
            self.assertTrue(kw['use_cache']);self.assertEqual(kw['past_key_value'].calls,0)
        handles=[]
        for i,layer in enumerate(d.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(watch,with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(lambda m,a,o,i=i:ffns.append(i)))
        handles.append(d.norm.register_forward_hook(lambda *_:norms.append(1)))
        try:
            output=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p,observer=observe)
            output.last_hidden_state[:,60].square().sum().backward()
        finally:
            for h in handles:h.remove()
        self.assertEqual(calls,list(contract.ATTENTION_SCHEDULE))
        self.assertEqual(ffns,[i for i,g in contract.BLOCK_SCHEDULE]);self.assertEqual(norms,[1])
        self.assertEqual(len(set(map(id,slots))),56);self.assertEqual(len(d.last_cache_audit),56)
        for i in range(32):
            expected=2 if 7<=i<=30 else 1
            self.assertEqual(sum(c[0]==i for c in calls),expected)
            self.assertEqual(ffns.count(i),2 if 17<=i<28 else 1)
        self.assertGreater(float(x.grad[:,:52].abs().sum()),0.)
        for slot in slots:
            self.assertEqual(slot.calls,1)
            with self.assertRaises(ValueError):slot.update(*slot.combined,slot.physical)


    def test_causality_no_future_gold_leak_with_open_gates(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        with torch.no_grad():
            y=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p).last_hidden_state
            changed=x.clone();changed[:,p+1:]=torch.randn_like(changed[:,p+1:])*10
            z=d(inputs_embeds=changed,attention_mask=mask,answer_prefix_length=p).last_hidden_state
        torch.testing.assert_close(y[:,:p+1],z[:,:p+1],rtol=0.,atol=0.)


    def test_first_update_all_B_projector_reentry_gates_then_A_learning_frozen(self):
        wrapped,batch=self.batch();d=wrapped.audio_lm.text_model.model.model
        frozen=model.frozen_digest(wrapped)
        opt=preflight.build_optimizer(wrapped,contract.geometry(272824))
        for step in range(2):
            opt.zero_grad(set_to_none=True);wrapped(batch).backward();model.gradient_audit(wrapped,detailed=True)
            for n,p in wrapped.named_parameters():
                if not p.requires_grad:continue
                if n.endswith('.lora_a'):
                    if step==0:self.assertEqual(float(p.grad.abs().sum()),0.,n)
                    else:self.assertGreater(float(p.grad.abs().sum()),0.,n)
                else:self.assertGreater(float(p.grad.abs().sum()),0.,n)
            opt.step()
        self.assertEqual(model.frozen_digest(wrapped),frozen)


    def test_fp64_single_outer_projection_gate_formula_and_gradients(self):
        torch.manual_seed(128)
        actual=adapters.HybridAdapters(7,adapters.AdapterConfig()).double();reference=copy.deepcopy(actual)
        with torch.no_grad():
            actual.reentry.weight.normal_(std=.3);actual.norm.weight.uniform_(.6,1.3)
            actual.beta_logits.fill_(.7);actual.step_embeddings.normal_(std=.02)
            reference.load_state_dict(actual.state_dict())
        u=torch.randn(2,4,7,dtype=torch.float64,requires_grad=True)
        y=torch.randn_like(u,requires_grad=True);ur=u.detach().clone().requires_grad_(True);yr=y.detach().clone().requires_grad_(True)
        got=actual.enter(u,y);projected=(yr-ur)@reference.reentry.weight.T
        normalized=projected/torch.sqrt(projected.square().mean(-1,keepdim=True)+1e-5)*reference.norm.weight
        want=ur+reference.beta_logits[0].sigmoid()*normalized+reference.step_embeddings[0]
        torch.testing.assert_close(got,want,rtol=1e-12,atol=1e-12)
        w=torch.sin(torch.arange(got.numel(),dtype=torch.float64)).reshape_as(got)
        (got*w).sum().backward();(want*w).sum().backward()
        torch.testing.assert_close(u.grad,ur.grad,rtol=1e-11,atol=1e-11)
        torch.testing.assert_close(y.grad,yr.grad,rtol=1e-11,atol=1e-11)
        for n,v in actual.named_parameters():
            if 'inner_gate_logits' in n:self.assertIsNone(v.grad)
            else:torch.testing.assert_close(v.grad,dict(reference.named_parameters())[n].grad,rtol=1e-11,atol=1e-11)


    def test_diagnostics_valid_text_and_all_inner_paths(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;d.collect_diagnostics=True
        x,mask,p=self.inputs(d);seen={}
        with torch.no_grad():
            d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p,
              observer=lambda k,v:seen.update(v) if k=='outer_reentry' else None)
        info=d.last_diagnostics
        self.assertEqual((info['attention_calls'],info['ffn_calls'],info['block_calls']),(56,43,43))
        self.assertEqual(info['valid_text_tokens'],17)
        self.assertEqual(len(info['inner_paths']),13)
        expected=(seen['y1']-seen['u1'])[mask[:,52:].bool()].square().mean().sqrt()
        self.assertAlmostEqual(info['outer_delta_rms'],float(expected),places=6)
        self.assertEqual(info['output'],'first_audio_exit_plus_second_text_exit')
        json.dumps(info)


    def test_independent_primary_outer_inner_banks_beta_and_region_gates_affect_output(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        with torch.no_grad():
            base=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p).last_hidden_state.clone()
            targets=[('beta',d.adapters.beta_logits)]
            targets += [(b,d.layers[24].self_attn.q_proj.banks[b].lora_b) for b in ('primary','outer_g2')]
            targets += [(f'inner{i}',d.layers[i].self_attn.q_proj.banks['inner'].lora_b) for i in (7,16,28,30)]
            targets += [(f'gate{i}',d.adapters.inner_gate_logits[f'layer{i}_g1']) for i in (7,16,28,30)]
            for n,param in targets:
                old=param.clone()
                try:
                    param.add_(.8 if n=='beta' or n.startswith('gate') else torch.randn_like(param)*.1)
                    changed=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p).last_hidden_state
                    self.assertGreater(float((changed-base).abs().max()),1e-6,n)
                finally:param.copy_(old)


    def test_context_exception_invalid_masks_positions_caches_and_geometry(self):
        wrapped,_,_=tiny_bundle(self.tokens);d=wrapped.audio_lm.text_model.model.model
        with self.assertRaises(RuntimeError):
            with adapters.lora_context(d.layers[28].self_attn,'inner'):raise RuntimeError('injected')
        wrapped.audit();x,mask,p=self.inputs(d)
        for extras in (dict(position_ids=torch.arange(62)[None].expand(2,-1)),dict(use_cache=True),
                       dict(answer_prefix_length=52),dict(past_key_values=object()),dict(num_passes=2)):
            args=dict(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p);args.update(extras)
            with self.assertRaises(ValueError):d(**args)
        for index in (0,55,58):
            bad=mask.clone();bad[0,index]=0
            with self.assertRaises(ValueError):d(inputs_embeds=x,attention_mask=bad,answer_prefix_length=p)
        d.gradient_checkpointing=True
        with self.assertRaises(ValueError):d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p)
        d.gradient_checkpointing=False
        with self.assertRaises(ValueError):recurrent.install(wrapped.audio_lm.text_model.model)


    def test_lr_endpoints_full_schedule_exact_tail_coverage(self):
        g = contract.geometry(272824)
        self.assertEqual((g['total_steps'], g['warmup_steps'], g['last_update_rows']), (8526, 427, 56))
        self.assertEqual(g['checkpoint_steps'], [2132, 4263, 6395, 8526])
        self.assertEqual([contract.lr_at(i, g) for i in (0, 426, 8525)], [1e-6, 1e-4, 1e-5])
        self.assertEqual(contract.lr_at(0, g, 'projector'), 2e-5)
        self.assertEqual(contract.lr_at(8525, g, 'projector'), 2e-6)
        for i in range(8526):
            from samsone356m_s2_l18_28x3_delta_reentry_sigmoid0.contract import lr_at as reference_lr
            for group in contract.LR_GROUPS:
                self.assertEqual(contract.lr_at(i,g,group),reference_lr(i,g,group))
            self.assertEqual(contract.lr_at(i, g, 'other'), contract.lr_at(i, g, 'no_decay'))
            self.assertEqual(contract.lr_at(i, g, 'projector'), contract.lr_at(i, g, 'projector_no_decay'))
        for count in (1, 7, 8, 17, 56, 64, 65):
            geo = contract.geometry(count)
            observed = [i for update in range(geo['steps_per_epoch']) for rank in range(8)
                        for micro in train.update_indices(list(range(count)), update, rank, geo) for i in micro]
            self.assertEqual(sorted(observed), list(range(count)))

    def test_complete_answer_ce_independent_and_audio_once(self):
        wrapped, batch = self.batch(); wrapped.eval()
        native = wrapped.audio_lm
        with patch.object(native.audio_encoder, 'forward', wraps=native.audio_encoder.forward) as encoder, \
             patch.object(native.projector, 'forward', wraps=native.projector.forward) as projector:
            got = wrapped(batch)
        self.assertEqual(encoder.call_count, 1); self.assertEqual(projector.call_count, 1)
        args = wrapped.prepare_inputs(batch); labels = args.pop('labels')
        h = native.text_model.model.model(**args).last_hidden_state
        logits = native.text_model.model.lm_head(h[:, :-1])
        expected = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        torch.testing.assert_close(got, expected)
        self.assertEqual(int((labels == 0).sum()), 2)

    def test_checkpoint_roundtrip_rejects_wrong_bank_lr_or_frozen_value(self):
        wrapped, batch = self.batch(); g = contract.geometry(2, 1, 1, 1)
        c = dict(geometry=g, recipe=contract.RECIPE)
        opt = preflight.build_optimizer(wrapped, g)
        wrapped(batch).backward(); opt.step()
        for group in opt.param_groups: group['lr'] = contract.lr_at(1, g, group['lr_group'])
        saved = checkpoint.payload(wrapped, opt, c, 1, [checkpoint.rng_state(torch.device('cpu'))], model.frozen_digest(wrapped))
        path = self.folder/'roundtrip.ckpt'; checkpoint.save(path, saved)
        saved = torch.load(path, weights_only=True)
        self.assertEqual(checkpoint.validate(saved, wrapped, opt, c), 1)
        fresh, _, _ = tiny_bundle(self.tokens); fresh.load_state_dict(saved['state_dict'], strict=True)
        for n, p in wrapped.state_dict().items(): self.assertTrue(torch.equal(p, fresh.state_dict()[n]), n)
        self.assertEqual(saved['schema_version'],11)
        for edit in ({'schema_version': 10}, {'schema_version': 9}, {'schema_version': 8}, {'schema_version': 6}, {'route': 'samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1'},
                     {'adapter_config': {}}, {'adapter_config': {**saved['adapter_config'], 'reentry_init': 'zero'}}, {'cursor': [3, 0]}):
            with self.assertRaises(ValueError): checkpoint.validate({**saved, **edit}, wrapped, opt, c)
        for kind in ('frozen', 'bank', 'lr', 'moments', 'gate', 'old_exit'):
            bad = copy.deepcopy(saved)
            if kind == 'frozen':
                n = next(n for n in bad['state_dict'] if n.endswith('.base.weight')); bad['state_dict'][n].add_(1)
            elif kind == 'bank':
                n = next(n for n in bad['state_dict'] if '.inner.lora_b' in n); del bad['state_dict'][n]
            elif kind == 'lr': bad['optimizer']['param_groups'][0]['lr'] *= 2
            elif kind == 'moments': next(iter(bad['optimizer']['state'].values()))['exp_avg'].fill_(float('nan'))
            elif kind == 'gate':
                n = next(n for n in bad['state_dict'] if n.endswith('.beta_logits'))
                bad['state_dict'][n] = torch.zeros(2,1,1,16)
            else:
                bad['state_dict']['audio_lm.text_model.model.model.adapters.exit_alpha'] = torch.zeros(1, 1, 16)
            with self.assertRaises(ValueError): checkpoint.validate(bad, wrapped, opt, c)

    def test_real960_gqa_separate_core_upper_banks_reentry_projector_backward(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        from samsone.models.projectors import NonLinearProjector
        cfg=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=32,
            num_attention_heads=15,num_key_value_heads=5,rope_theta=100000.,attention_dropout=0.)
        cfg._attn_implementation='sdpa';ac=adapters.AdapterConfig()
        layers={i:LlamaDecoderLayer(cfg,i).requires_grad_(False) for i in (24,28)}
        for i,layer in layers.items():
            for parent,name in adapters.LORA_TARGETS:
                owner=getattr(layer,parent);module=adapters.MultiLoRALinear(getattr(owner,name),ac)
                if i==24:module.add_bank('outer_g2',16,32.,0.)
                if i==28 and parent=='self_attn':module.add_bank('inner',8,16.,.05)
                setattr(owner,name,module)
        projector=NonLinearProjector(384,960)
        h=projector(torch.randn(1,50,384),torch.ones(1,50))[0][:,:6];u1=h[:,3:]
        rope=LlamaRotaryEmbedding(cfg)(h,torch.arange(6)[None]);attention=torch.ones(1,6,dtype=torch.long)
        reentry=adapters.HybridAdapters(960,ac)
        def run(i,x,g,start,prefix=None):
            layer=layers[i]
            cache=recurrent.CaptureSlot(i,start,prefix);bank='primary' if g==1 else 'outer_g2'
            with adapters.lora_context(layer.self_attn,bank):
                out,_=layer.self_attn(layer.input_layernorm(x),attention_mask=recurrent.causal_mask(attention,start,6-start,h.dtype),
                    position_embeddings=tuple(v[:,start:] for v in rope),past_key_value=cache,cache_position=torch.arange(start,6))
            z=x+out
            if i==28:
                inner=recurrent.CaptureSlot(i,5,cache.prefix(5))
                with adapters.lora_context(layer.self_attn,'inner'):
                    out,_=layer.self_attn(layer.input_layernorm(z[:,5:]),attention_mask=recurrent.causal_mask(attention,5,1,h.dtype),
                        position_embeddings=tuple(v[:,5:] for v in rope),past_key_value=inner,cache_position=torch.arange(5,6))
                z=torch.cat((z[:,:5],z[:,5:]+reentry.inner_gate_logits['layer28_g1'].sigmoid()*out),1)
            with adapters.lora_context(layer.mlp,bank):z=z+layer.mlp(layer.post_attention_layernorm(z))
            return z,cache.prefix(3)
        y1,audio=run(24,h,1,0)
        u2=reentry.enter(u1,y1[:,3:])
        y2,_=run(24,u2,2,3,audio)
        output,_=run(28,torch.cat((y1[:,:3],y2),1),1,0)
        output.square().mean().backward()
        for p in projector.parameters():self.assertGreater(float(p.grad.abs().sum()),0.)
        for layer in layers.values():
            for m in layer.modules():
                if isinstance(m,adapters.MultiLoRALinear):
                    self.assertIsNone(m.base.weight.grad)
                    for bank in m.banks.values():self.assertGreater(float(bank.lora_b.grad.abs().sum()),0.)
        for n,p in reentry.named_parameters():
            if 'inner_gate_logits' not in n or 'layer28_' in n:self.assertGreater(float(p.grad.abs().sum()),0.,n)


    def test_split_padding_can_exceed500_but_real_length_guard_and_predictor_mask(self):
        wrapped,batch=self.batch();wrapped.eval()
        batch['context_ids']=torch.full((2,430),6,dtype=torch.long)
        batch['context_lengths']=torch.tensor([430,5])
        batch['answer_ids']=torch.full((2,440),7,dtype=torch.long)
        batch['answer_lengths']=torch.tensor([10,440])
        batch['answer_response']=torch.zeros(2,440,dtype=torch.long)
        for i,n in enumerate((10,440)):
            batch['answer_ids'][i,n-1:]=0;batch['answer_response'][i,1:n]=1
        args=wrapped.prepare_inputs(batch)
        self.assertEqual(args['inputs_embeds'].shape[1],922);self.assertEqual(args['answer_prefix_length'],482)
        self.assertEqual(args['attention_mask'].sum(-1).tolist(),[492,497])
        bad=copy.deepcopy(batch);bad['answer_response'][0,0]=1
        with self.assertRaises(ValueError):wrapped.prepare_inputs(bad)
        batch['context_lengths'][1]=9
        with self.assertRaisesRegex(ValueError,'exceeds 500'):wrapped.prepare_inputs(batch)


    def test_cpu_admission_complete_contract_and_no_audit_decode(self):
        from samsone_stage1 import common
        f = training_fixture(self.folder/'data', 2)
        bundle = tiny_bundle(self.tokens)
        initial = self.folder/'initial.ckpt'; torch.save({'state_dict': bundle[0].state_dict()}, initial)
        bundle[2]['checkpoint_sha256'] = contract.identity(initial)['sha256']
        args = SimpleNamespace(data_dir=f.output, text_model_dir=str(self.tokens), checkpoint=initial,
            whisper_dir=str(common.WHISPER_CONFIG_DIR), index_cache_root=self.folder/'cache',
            output_root=self.folder/'new', config_output=self.folder/'admission.json',
            resume_checkpoint=None, stage_workers=2, loader_workers=2)
        with patch.object(model, 'build', return_value=bundle) as build, \
             patch('samsone_stage1.audio.load_audio', side_effect=AssertionError('no full audio audit')):
            admitted = preflight.prepare(args)
        self.assertEqual(build.call_count, 1)
        self.assertEqual(admitted['trainability']['frozen_original_trainable'], 0)
        self.assertEqual(admitted['contract']['recipe'], contract.RECIPE)
        self.assertEqual(admitted['contract']['geometry']['global_batch_size'], 64)
        self.assertEqual(contract.load_sealed(args.config_output)['status'], 'READY_FOR_GPU')

    def test_full_config_and_bpe_identity_reject_same_shape_change(self):
        path = self.tokens/'config.json'; raw = path.read_bytes()
        cfg = json.loads(raw); cfg['rope_theta'] *= 2
        path.write_text(json.dumps(cfg))
        with self.assertRaises(ValueError): data.native_tokenizer(self.tokens)
        path.write_bytes(raw)
        path = self.tokens/'tokenizer.json'
        tok = json.loads(path.read_text(encoding='utf-8'))
        vocab = copy.deepcopy(tok['model']['vocab'])
        tok['normalizer'] = dict(type='Lowercase')
        path.write_text(json.dumps(tok), encoding='utf-8')
        self.assertEqual(json.loads(path.read_text())['model']['vocab'], vocab)
        with self.assertRaises(ValueError): data.native_tokenizer(self.tokens)

    def test_staging_raw_bytes_owned_cleanup(self):
        from types import SimpleNamespace
        f=training_fixture(self.folder/"data",2)
        index=data.build_index(f.output,self.tokens,self.folder/"cache")
        records=data.Records(index);self.addCleanup(records.close)
        root=self.folder/"staged"
        with patch.object(staging,"validate_root",lambda x:Path(x)),patch.object(staging,"remaining_memory",return_value=None), \
             patch.object(staging.shutil,"disk_usage",return_value=SimpleNamespace(free=2**50)):
            producer=staging.Stager(records,root,"fixture",2)
            try:
                producer.thread.join(timeout=15)
                self.assertTrue(producer.complete);self.assertIsNone(producer.error)
                for source in (f.avwav,f.mcqwav):
                    self.assertEqual(source.read_bytes(),(root/staging.local_name(str(source.resolve()))).read_bytes())
                with self.assertRaises(ValueError):staging.cleanup(root,"wrong")
            finally:
                producer.close();staging.cleanup(root,"fixture")
        self.assertFalse(root.exists())

    def test_real_two_rank_training_clip_and_continuous_vs_two_resume_positions(self):
        f = training_fixture(self.folder / "data", 9)
        index = data.build_index(f.output, self.tokens, self.folder / "cache")
        seal = data.verify_index(index)
        # Explicit CPU geometry includes a final window with an empty rank.
        # The production CLI remains fixed at 8 ranks/micro2/GA4/GBS64.
        g = contract.geometry(9, 2, 2, 2)
        c = {"recipe": contract.RECIPE, "code": contract.code_identity(), "geometry": g,
             "index_seal": seal["seal_sha256"], "dataset_seal": seal["binding"]["dataset_seal"]}
        config = {"contract": c, "index_dir": str(index), "data_dir": str(f.output),
                  "text_model_dir": str(self.tokens), "output_root": str(self.folder / "continuous"),
                  "resume_checkpoint": None, "resume_step": 0, "loader_workers": 2, "stage_workers": 2}
        def launch(value, stop=None):
            path = self.folder / "worker.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "USE_LIBUV": "0",
                   "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "WORLD_SIZE": "2",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}
            processes, streams = [], []
            try:
                for rank in range(2):
                    log = self.folder / f"worker_{time.time_ns()}_{rank}.log"
                    stream = log.open("wb"); streams.append((stream, log))
                    command = [sys.executable, "-u", "-B", str(ROOT / "tests/samsone356m_dual_prefix_attn2_cpu_worker.py"), str(path)]
                    if stop is not None: command.append(str(stop))
                    processes.append(subprocess.Popen(command, env={**env, "RANK": str(rank), "LOCAL_RANK": str(rank)},
                                                      stdout=stream, stderr=subprocess.STDOUT))
                for process, (_, log) in zip(processes, streams):
                    self.assertEqual(process.wait(timeout=240), 0, log.read_text(encoding="utf-8", errors="replace")[-18000:])
            finally:
                for p in processes:
                    if p.poll() is None: p.kill()
                    p.wait()
                for stream, _ in streams: stream.close()
        def final(value):
            root = Path(value["output_root"]) / "formal"
            report = json.loads((root / "training_report.json").read_text())
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["total_training_rows"], 18)
            self.assertEqual(report["optimizer_steps"], 4)
            grads = json.loads((root / "first_gradient_rank0.json").read_text())
            self.assertEqual(grads["clip_max_norm"], 1.)
            self.assertGreater(grads["pre_clip_l2"], 0)
            return torch.load(root / "checkpoints/model--step-4.ckpt", weights_only=True)
        launch(config)
        expected = final(config)
        for stop in (1, 2):
            resumed = dict(config, output_root=str(self.folder / f"resume{stop}"))
            launch(resumed, stop)
            resumed.update(resume_checkpoint=str(Path(resumed["output_root"])/f"formal/checkpoints/model--step-{stop}.ckpt"),
                           resume_step=stop)
            launch(resumed)
            actual = final(resumed)
            stats = {"resume_step": stop, "bitwise_equal": True, "max_abs": {}}
            for field, values, other in (("model", expected["state_dict"], actual["state_dict"]),
                    ("optimizer", {f"{i}.{n}": t for i, s in expected["optimizer"]["state"].items() for n, t in s.items()},
                     {f"{i}.{n}": t for i, s in actual["optimizer"]["state"].items() for n, t in s.items()})):
                for name, tensor in values.items():
                    right = other[name]
                    exact = field == "model" and not model.trainable_name(name) or field == "optimizer" and name.endswith(".step")
                    stats["bitwise_equal"] &= torch.equal(tensor, right)
                    delta = float((tensor.double()-right.double()).abs().max())
                    stats["max_abs"][field] = max(delta, stats["max_abs"].get(field, 0.))
                    if exact:
                        self.assertTrue(torch.equal(tensor, right), name)
                    else:
                        scale = max(float(tensor.abs().max()), float(right.abs().max()))
                        eps = 16 * torch.finfo(torch.float32).eps
                        torch.testing.assert_close(tensor, right, rtol=eps, atol=eps*scale, msg=name)
            self.assertEqual(expected["scheduler"], actual["scheduler"])
            self.assertEqual(expected["cursor"], actual["cursor"])
            self.assertEqual(len(expected["random_state_by_rank"]), 2)
            for left_rng, right_rng in zip(expected["random_state_by_rank"], actual["random_state_by_rank"]):
                self.assertEqual(left_rng["python"], right_rng["python"])
                self.assertEqual(left_rng["numpy"][0], right_rng["numpy"][0])
                self.assertTrue(torch.equal(left_rng["numpy"][1], right_rng["numpy"][1]))
                self.assertEqual(left_rng["numpy"][2:], right_rng["numpy"][2:])
                self.assertTrue(torch.equal(left_rng["torch"], right_rng["torch"]))
                self.assertIsNone(left_rng["cuda"]); self.assertIsNone(right_rng["cuda"])
            stats["rank_rng_equal"] = True
            LAST_RESUME_COMPARISONS.append(stats)
            print(json.dumps(stats), flush=True)

    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 frozen_base32", preview.stdout)
        self.assertIn("gpus=8", preview.stdout)
        for setting in ("GBS64 micro2 GA4", "other_lr=warmup_1e-6_to_1e-4_then_cosine_1e-5", "frozen_base32", "samsone_356m_model_bf16.ckpt",
                        "attention56 ffn43", "inner_L8-17_L29-31", "late_L29-31", "trainable_expected=14563200"):
            self.assertIn(setting, preview.stdout)
        self.assertIn("data/Mizar/s2_samsone_paths_filtered_v2", preview.stdout)
        self.assertIn("samsone356m_s2_", preview.stdout)
        self.assertIn("epochs2", preview.stdout)
        conda = self.folder / "conda with spaces/etc/profile.d/conda.sh"
        conda.parent.mkdir(parents=True)
        conda.write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n', encoding="utf-8", newline="\n")
        binaries = self.folder / "bin"
        binaries.mkdir()
        (binaries / "python").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" "CUDA=$CUDA_VISIBLE_DEVICES" > "$CPU_CAPTURE"\nexit "${FAIL_CPU:-0}"\n', encoding="utf-8", newline="\n")
        (binaries / "vc").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$VC_CAPTURE"\n', encoding="utf-8", newline="\n")
        for path in binaries.iterdir(): path.chmod(0o755)
        cpu, vc = self.folder / "cpu.txt", self.folder / "vc.txt"
        env = {**os.environ, "RSMOL_CONDA_BASE": conda.parents[2].as_posix(),
               "CPU_CAPTURE": cpu.as_posix(), "VC_CAPTURE": vc.as_posix()}
        def call(*options, fail="0"):
            return subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
                "test", binaries.as_posix(), wrapper.as_posix(), "--data-dir", "data with spaces",
                "--output-dir", "output with spaces", *options], env={**env, "FAIL_CPU": fail}, capture_output=True, text=True)
        result = call("--preflight-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(vc.exists())
        result = call()
        self.assertEqual(result.returncode, 0, result.stderr)
        submitted = vc.read_text().splitlines()
        self.assertEqual(submitted.count("submit"), 1)
        self.assertEqual(submitted[submitted.index("-g")+1], "8")
        self.assertEqual(submitted[submitted.index("-p")+1], "pdgpu-3090")
        self.assertEqual(submitted[submitted.index("-c")+1], "64")
        self.assertEqual(submitted[submitted.index("-m")+1], "256G")
        self.assertEqual(submitted[submitted.index("-n")+1], "1")
        self.assertIn("data with spaces", cpu.read_text().splitlines())
        self.assertIn("CUDA=", cpu.read_text().splitlines())
        vc.unlink()
        self.assertNotEqual(call(fail="7").returncode, 0)
        self.assertFalse(vc.exists())

    def test_gpu_bash_failure_always_invokes_owned_cleanup(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        binaries = self.folder / "bin"
        binaries.mkdir()
        activate = self.folder / "conda/etc/profile.d/conda.sh"
        activate.parent.mkdir(parents=True)
        activate.write_text('conda() { return 0; }\n', newline="\n")
        (binaries / "python").write_text('#!/usr/bin/env bash\nif [[ "$*" == *"print(load_sealed"* ]]; then printf "%s\\n" "$OUT_ROOT"; fi\nprintf "%s\\n" "$@" >> "$CAPTURE"\n', newline="\n")
        (binaries / "torchrun").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\nexit 7\n', newline="\n")
        (binaries / "flock").write_text('#!/usr/bin/env bash\nexit 0\n', newline="\n")
        for path in binaries.iterdir(): path.chmod(0o755)
        capture = self.folder / "calls"
        env = {**os.environ, "RSMOL_CONDA_BASE": activate.parents[2].as_posix(), "CAPTURE": capture.as_posix(),
               "OUT_ROOT": (self.folder / "outer with spaces").as_posix()}
        result = subprocess.run([bash, "-c", 'bin="$1"; if command -v cygpath >/dev/null; then bin=$(cygpath -u "$bin"); fi; export PATH="$bin:$PATH"; shift; bash "$@"',
            "test", binaries.as_posix(), (contract.PACKAGE / "run.sh").as_posix(), "config with spaces"], env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 7, result.stderr)
        calls = capture.read_text().splitlines()
        self.assertIn("--nproc_per_node=8", calls)
        self.assertIn("samsone356m_s2_l18_28x2_attn2_dual_prefix.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)


    def test_primary_initialization_and_global_rng_exact_match_delta_reference(self):
        from samsone356m_delta_reentry_fixture import tiny_bundle as reference_bundle
        actual,_,_=tiny_bundle(self.tokens);rng=torch.get_rng_state().clone()
        reference,_,_=reference_bundle(self.tokens)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        other=reference.state_dict()
        for n,v in actual.state_dict().items():
            if '.banks.primary.' in n or not model.trainable_name(n) or n.endswith(('.reentry.weight','.norm.weight')):
                self.assertTrue(torch.equal(v,other[n]),n)
        from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as native_bundle
        from samsone356m_s2_l18_28x3_delta_reentry_sigmoid0 import model as source_model
        from samsone356m_s2_l18_28x3_delta_reentry_sigmoid0 import adapters as source_adapters
        native,_,_=native_bundle(self.tokens,width=16,wrap=False);before=torch.get_rng_state().clone()
        ref=source_model.TrainingModel(copy.deepcopy(native),source_adapters.AdapterConfig())
        after=torch.get_rng_state().clone();torch.set_rng_state(before)
        actual=model.TrainingModel(copy.deepcopy(native),adapters.AdapterConfig())
        self.assertTrue(torch.equal(after,torch.get_rng_state()))
        for n,v in actual.state_dict().items():
            if '.banks.primary.' in n:self.assertTrue(torch.equal(v,ref.state_dict()[n]),n)


    def test_padding_inert_mask_visibility_and_recipe_json_roundtrip(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        for start in (0,52,p):
            visibility=recurrent.causal_mask(mask,start,62-start,x.dtype)[:,0].isfinite()
            for b in range(2):
                for q in range(start,62):
                    self.assertEqual(visibility[b,q-start].tolist(),
                        [bool(mask[b,k]) and k<=q if bool(mask[b,q]) else k==q for k in range(62)])
        with torch.no_grad():
            original=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p).last_hidden_state
            changed=x.clone();changed[~mask.bool()]=1e6
            altered=d(inputs_embeds=changed,attention_mask=mask,answer_prefix_length=p).last_hidden_state
        torch.testing.assert_close(original,altered,rtol=0.,atol=0.)
        self.assertEqual(float(original[~mask.bool()].abs().sum()),0.)
        self.assertEqual(json.loads(json.dumps(contract.RECIPE)),contract.RECIPE)


    def test_cache_source_own_primary_after_core_attached_readonly_wrong_layer_rejected(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);events=[];outer={}
        def observe(k,v):
            if k=='attention':events.append(v)
            if k=='outer_reentry':outer.update(v)
        got=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p,observer=observe).last_hidden_state
        index={(v['layer'],v['outer'],v['repeat']):v for v in events}
        for i in range(17,28):
            old=index[i,1,1]['cache'];current=index[i,2,1]['cache']
            for saved,original in zip(current.seed,old.combined):
                torch.testing.assert_close(saved,original[:,:,:52],rtol=0.,atol=0.)
                self.assertIsNotNone(saved.grad_fn);self.assertTrue(saved.requires_grad)
        for i in (*range(7,17),28,29,30):
            self.assertNotIn((i,2,2),index)
            current=index[i,1,1]['cache'];inner=index[i,1,2]['cache']
            boundary=p if i>=28 else 52
            for saved,now in zip(inner.seed,current.combined):
                torch.testing.assert_close(saved,now[:,:,:boundary],rtol=0.,atol=0.)
                self.assertIsNotNone(saved.grad_fn);self.assertTrue(saved.requires_grad)
                self.assertNotEqual(saved.data_ptr(),now.data_ptr())
        # Upper primary attention is downstream of the completed core repeat.
        self.assertEqual([(v['layer'],v['outer']) for v in events if v['repeat']==1],list(contract.BLOCK_SCHEDULE))
        # Direct task-path gradients through both frozen cache types.
        grads=torch.autograd.grad(index[28,1,2]['output'].square().sum(),index[28,1,2]['cache'].seed,retain_graph=True)
        self.assertTrue(all(float(g.abs().sum())>0 for g in grads))
        grads=torch.autograd.grad(index[20,2,1]['output'].square().sum(),index[20,2,1]['cache'].seed,retain_graph=True)
        self.assertTrue(all(float(g.abs().sum())>0 for g in grads))
        stale=literal_reference(d,x,mask,p,wrong_layer_prefix=True)
        self.assertGreater(float((got-stale).detach().abs().max()),1e-5)
        saved=[tuple(v.clone() for v in e['cache'].combined) for e in events]
        got[:,60].square().sum().backward()
        for e,old in zip(events,saved):
            for v,w in zip(e['cache'].combined,old):self.assertTrue(torch.equal(v,w))

    def test_detached_cache_negative_controls_break_expected_input_gradients(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        ref=copy.deepcopy(d);xr=x.detach().clone().requires_grad_(True)
        true=literal_reference(d,x,mask,p)
        for kwargs in (dict(detach_outer=True),dict(detach_inner=True)):
            ref.zero_grad(set_to_none=True);xr.grad=None
            negative=literal_reference(ref,xr,mask,p,**kwargs)
            torch.testing.assert_close(true,negative,rtol=0.,atol=0.)
            w=torch.sin(torch.arange(true.numel())).reshape_as(true)
            left=torch.autograd.grad((true*w).sum(),x,retain_graph=True)[0]
            right=torch.autograd.grad((negative*w).sum(),xr)[0]
            self.assertGreater(float((left-right).abs().max()),1e-5)

    def test_late_inner_updates_first_answer_predictor_and_only_target_interval(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);records=[]
        with torch.no_grad():
            base=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p,
                   observer=lambda k,v:records.append(v) if k=='inner' else None).last_hidden_state
            gate=d.adapters.inner_gate_logits['layer30_g1'];old=gate.clone();gate.fill_(-1000.)
            changed=d(inputs_embeds=x,attention_mask=mask,answer_prefix_length=p).last_hidden_state
            gate.copy_(old)
        self.assertGreater(float((base[:,p]-changed[:,p]).abs().max()),1e-5)
        torch.testing.assert_close(base[:,:p],changed[:,:p],rtol=0.,atol=0.)
        for v in records:
            boundary=p if v['layer']>=28 else 52
            self.assertEqual(v['boundary'],boundary)
            local=boundary-v['start']
            want=(v['input']+v['gate']*v['output'])*mask[:,boundary:,None]
            torch.testing.assert_close(v['before_ffn'][:,local:],want,rtol=0.,atol=0.)
