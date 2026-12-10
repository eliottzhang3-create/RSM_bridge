"""Two independent recurrent ranges: explicit math/gradients, KV scopes and exact DDP resume."""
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
from samsone356m_dual_delta_fixture import tiny_bundle, tokenizer_files
from samsone356m_s2_training_fixture import training_fixture
from samsone356m_s2_l10_18x2_l20_28x2_delta import adapters, checkpoint, contract, data, model, preflight, recurrent, train, staging
ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


def literal_reference(decoder,inputs,attention,p,detach_stage=None,stale_stage2=False):
    """Independent effective matrices, explicit causal softmax and two ranges."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    pos=(attention.long().cumsum(-1)-1).clamp_min(0)
    cos,sin=decoder.rotary_emb(inputs,pos);width,batch=inputs.shape[1],inputs.shape[0]
    visible=torch.tensor([[[bool(attention[b,k]) and k<=q if bool(attention[b,q]) else k==q
        for k in range(width)] for q in range(width)] for b in range(batch)],device=inputs.device)
    old_kv={}
    def norm(module,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+module.variance_epsilon)*module.weight
    def project(module,x,bank):
        a=module.banks[bank]
        return F.linear(x,module.base.weight,module.base.bias)+F.linear(F.linear(x,a.lora_a),a.lora_b)*a.scale
    def block(i,x,bank='primary',start=0,prefix=None):
        layer=decoder.layers[i];att=layer.self_attn;d=att.head_dim;length=x.shape[1]
        z=norm(layer.input_layernorm,x)
        q=project(att.q_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        k=project(att.k_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        v=project(att.v_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,cos[:,start:],sin[:,start:])
        if prefix is not None:k,v=torch.cat((prefix[0],k),-2),torch.cat((prefix[1],v),-2)
        kv=k,v
        k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        v=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
        probability=((q@k.transpose(-1,-2))*d**-.5).masked_fill(~visible[:,None,start:],float('-inf')).softmax(-1)
        h=x+project(att.o_proj,(probability@v).transpose(1,2).reshape_as(x),bank)
        z=norm(layer.post_attention_layernorm,h);mlp=layer.mlp
        h=h+project(mlp.down_proj,F.silu(project(mlp.gate_proj,z,bank))*project(mlp.up_proj,z,bank),bank)
        return h*attention[:,start:,None],kv
    def stage(name,start,end,h,boundary):
        u1=h[:,boundary:];prefixes=[]
        for i in range(start,end):
            h,kv=block(i,h)
            prefix=tuple(v[:,:,:boundary] for v in kv)
            if name=='stage1':old_kv[i-start]=kv
            if stale_stage2 and name=='stage2':
                prefix=tuple(v[:,:,:boundary] for v in old_kv[i-start])
            if detach_stage==name:prefix=tuple(v.detach() for v in prefix)
            prefixes.append(prefix)
        prefix_exit,y1=h[:,:boundary],h[:,boundary:]
        a=getattr(decoder.adapters,name)
        projected=F.linear(y1-u1,a.reentry.weight)
        normalized=projected*torch.rsqrt(projected.square().mean(-1,keepdim=True)+1e-5)*a.norm.weight
        suffix=(u1+a.beta_logits.sigmoid()*normalized+a.step_embeddings)*attention[:,boundary:,None]
        for i,prefix in zip(range(start,end),prefixes):
            suffix,_=block(i,suffix,name+'_loop',boundary,prefix)
        return torch.cat((prefix_exit,suffix),1)
    h=inputs*attention[:,:,None]
    for i in range(9):h,_=block(i,h)
    h=stage('stage1',9,18,h,52)
    h,_=block(18,h)
    h=stage('stage2',19,28,h,p)
    for i in range(28,32):h,_=block(i,h)
    return norm(decoder.norm,h)*attention[:,:,None]


class DualStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='samsone-dual-stage-')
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
            for a in (wrapped.audio_lm.text_model.model.model.adapters.stage1,
                      wrapped.audio_lm.text_model.model.model.adapters.stage2):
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
        self.assertEqual(wrapped.audit()['trainable_total'],16709120)
        self.assertEqual(adapters.expected_parameters(),dict(primary_lora=8683520,stage1_lora=2442240,
            stage2_lora=2442240,two_reentry=1848960))
        d=wrapped.audio_lm.text_model.model.model
        self.assertEqual(len(contract.BLOCK_SCHEDULE),50)
        opt=preflight.build_optimizer(wrapped,contract.geometry(272824))
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)));self.assertFalse(set(ids)&wrapped._frozen_original_parameter_ids)
        self.assertTrue(wrapped._projector_parameter_ids.issubset(set(ids)))
        self.assertEqual([g['weight_decay'] for g in opt.param_groups],[.01,0.,.01,0.])
        for i,layer in enumerate(d.layers):
            for parent,name in adapters.LORA_TARGETS:
                expected={'primary'}
                if 9<=i<18:expected.add('stage1_loop')
                if 19<=i<28:expected.add('stage2_loop')
                module=getattr(getattr(layer,parent),name)
                self.assertEqual(set(module.banks),expected)
                for key,bank in module.banks.items():
                    self.assertEqual(bank.lora_a.shape[0],16)
                    self.assertEqual(bank.scale,2.)
                    self.assertEqual(bank.dropout.p,0. if key=='primary' else .05)


    def test_data_question_options_split_preserves_all_native_tokens_and_labels(self):
        from samsone356m_s2_l18_28x3_delta_reentry_sigmoid0 import data as source_data
        f=training_fixture(self.folder/'data',2)
        with patch('samsone_stage1.audio.load_audio',side_effect=AssertionError('no audit decoding')):
            index=data.build_index(f.output,self.tokens,self.folder/'cache')
        records=data.Records(index);self.addCleanup(records.close)
        codec=data.text_dataset(data.native_tokenizer(self.tokens))
        original_ids={v:k for k,v in codec.reverse_map.items()}
        for i in range(len(records)):
            r=records[i];original=source_data.encode_record(f.rows[i],codec)
            for field in ('pre','post','response','question','suffix','suffix_response'):
                self.assertEqual(r[field],original[field])
            self.assertEqual(r['question']+r['suffix'],r['post'])
            start=r['answer_start_in_suffix']
            self.assertGreater(start,1)
            self.assertEqual(r['suffix_response'],[0]*start+[1]*(len(r['suffix'])-start))
            question=codec.tokenizer.decode([original_ids[t] for t in r['question']])
            suffix=codec.tokenizer.decode([original_ids[t] for t in r['suffix']])
            self.assertEqual(question.strip(),codec.text_preprocessor(f.rows[i]['question']).strip())
            self.assertTrue(suffix.lstrip().startswith('a)'),suffix)
            self.assertEqual(r['post'][-1],0);self.assertEqual(r['post'].count(0),1)
        # Neither an internal colon nor an option-like string in the question
        # may move the boundary away from the true end of the question.
        altered=copy.deepcopy(f.rows[0])
        altered['question']='In a) example: which sound is present?'
        altered['input']=altered['question']+' '+' '.join(f'{c}) {o}' for c,o in zip('abcd',altered['choices']))
        encoded=data.encode_record(altered,codec)
        q=codec.tokenizer.decode([original_ids[t] for t in encoded['question']])
        self.assertEqual(q.strip(),codec.text_preprocessor(altered['question']).strip())
        bad=copy.deepcopy(f.rows[0]);bad['question']='invalid schema'
        with self.assertRaises(ValueError):data.encode_record(bad,codec)
        self.assertEqual(index,data.build_index(f.output,self.tokens,self.folder/'cache'))


    def test_audio_question_options_padding_batch_vs_single_labels_and_positions(self):
        wrapped,batch=self.batch();wrapped.eval();self.perturb(wrapped)
        args=wrapped.prepare_inputs(batch);labels=args.pop('labels');p=args['options_prefix_length']
        self.assertTrue(torch.equal(args['attention_mask'][:,:52],torch.ones(2,52,dtype=torch.long)))
        d=wrapped.audio_lm.text_model.model.model
        with torch.no_grad():
            full=d(**args).last_hidden_state
            for i in range(2):
                valid=args['attention_mask'][i].bool()
                q,n=int(batch['question_lengths'][i]),int(batch['suffix_lengths'][i])
                single=d(inputs_embeds=args['inputs_embeds'][i:i+1,valid],
                    attention_mask=torch.ones(1,52+q+n,dtype=torch.long),options_prefix_length=52+q).last_hidden_state
                torch.testing.assert_close(full[i,valid],single[0],rtol=5e-5,atol=5e-6)
                target=batch['suffix_ids'][i,batch['suffix_response'][i].bool()]
                self.assertTrue(torch.equal(labels[i,labels[i]!=-100],target))
                first=int(torch.where(batch['suffix_response'][i].bool())[0][0])
                self.assertGreater(first,1)
                self.assertTrue(bool((labels[i,p:p+first]==-100).all()))
                self.assertNotEqual(labels[i,p+first],-100)
                self.assertEqual(args['position_ids'][i,valid].tolist(),list(range(52+q+n)))


    def test_two_identity_beta_half_reentries_and_each_stage_prefix_exit(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval()
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);entries={};exits={};blocks={}
        def observe(k,v):
            if k=='stage_reentry':entries[v['stage']]=v
            if k=='stage_exit':exits[v['stage']]=v
            if k=='block':blocks[v['layer'],v['bank']]=v
        with torch.no_grad():
            got=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p,observer=observe).last_hidden_state
            want=literal_reference(d,x,mask,p)
        torch.testing.assert_close(got,want,rtol=5e-5,atol=5e-6)
        for name,boundary,end in (('stage1',52,17),('stage2',p,27)):
            e=entries[name];delta=e['y1']-e['u1'];a=getattr(d.adapters,name)
            expected=(e['u1']+.5*delta*torch.rsqrt(delta.square().mean(-1,keepdim=True)+1e-5))*mask[:,boundary:,None]
            torch.testing.assert_close(e['u2'],expected)
            self.assertTrue(torch.equal(a.reentry.weight,torch.eye(d.config.hidden_size)))
            self.assertEqual(a.beta_logits.shape,(1,1,d.config.hidden_size))
            self.assertEqual(float(a.beta_logits.abs().sum()),0.)
            torch.testing.assert_close(exits[name]['output'][:,:boundary],e['prefix_exit'],rtol=0.,atol=0.)
            torch.testing.assert_close(exits[name]['target'],blocks[end,name+'_loop']['output'],rtol=0.,atol=0.)
        self.assertIs(entries['stage2']['entry'],blocks[18,'primary']['output'])
        self.assertIs(blocks[18,'primary']['input'],exits['stage1']['output'])
        self.assertFalse({id(v) for v in d.adapters.stage1.parameters()}&{id(v) for v in d.adapters.stage2.parameters()})


    def test_independent_literal_attention_recurrence_and_all_gradients(self):
        for backend in ('eager', 'sdpa'):
            wrapped, _, _ = tiny_bundle(self.tokens, attention=backend)
            wrapped.eval(); self.perturb(wrapped)
            d = wrapped.audio_lm.text_model.model.model
            independent = copy.deepcopy(d)
            x, mask, p = self.inputs(d); other = x.detach().clone().requires_grad_(True)
            got = d(inputs_embeds=x, attention_mask=mask, options_prefix_length=p).last_hidden_state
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

    def test_50_blocks_attention_ffn_exact_stage_order_masks_positions_and_caches(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);calls=[];ffns=[];norms=[];slots=[]
        positions=(mask.cumsum(-1)-1).clamp_min(0)
        def observe(k,v):
            if k=='block':
                marker='options' if v['start']==p else v['start']
                calls.append((v['layer'],v['bank'],marker))
                self.assertEqual(v['input'].shape[1],62-v['start'])
                if v['cache'] is not None:slots.append(v['cache'])
        def watch(m,a,kw):
            start=int(kw['cache_position'][0])
            self.assertTrue(torch.equal(kw['position_ids'],positions[:,start:]))
            self.assertEqual(kw['attention_mask'].shape,(2,1,62-start,62))
        handles=[]
        for i,layer in enumerate(d.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(watch,with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(lambda m,a,o,i=i:ffns.append(i)))
        handles.append(d.norm.register_forward_hook(lambda *_:norms.append(1)))
        try:
            output=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p,observer=observe)
            output.last_hidden_state[:,60].square().sum().backward()
        finally:
            for h in handles:h.remove()
        expected=([(i,'primary',0) for i in range(18)]+[(i,'stage1_loop',52) for i in range(9,18)]
                  +[(i,'primary',0) for i in range(18,28)]+[(i,'stage2_loop','options') for i in range(19,28)]
                  +[(i,'primary',0) for i in range(28,32)])
        self.assertEqual(calls,expected);self.assertEqual(calls,list(contract.BLOCK_SCHEDULE))
        self.assertEqual(ffns,[i for i,b,st in expected]);self.assertEqual(norms,[1])
        self.assertEqual(len(set(map(id,slots))),36);self.assertEqual(len(d.last_cache_audit),36)
        self.assertGreater(float(x.grad[:,:52].abs().sum()),0.)
        for slot in slots:
            with self.assertRaises(ValueError):
                slot.update(torch.zeros(2,1,1,8),torch.zeros(2,1,1,8),slot.physical)


    def test_causality_no_future_gold_leak_with_open_gates(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        with torch.no_grad():
            y=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p).last_hidden_state
            changed=x.clone();changed[:,p+1:]=torch.randn_like(changed[:,p+1:])*10
            z=d(inputs_embeds=changed,attention_mask=mask,options_prefix_length=p).last_hidden_state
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


    def test_fp64_two_independent_reentry_formulas_and_gradients(self):
        torch.manual_seed(128)
        actual=adapters.StageAdapters(7,adapters.AdapterConfig()).double()
        with torch.no_grad():
            for a in (actual.stage1,actual.stage2):
                a.reentry.weight.normal_(std=.3);a.norm.weight.uniform_(.6,1.3)
                a.beta_logits.normal_();a.step_embeddings.normal_(std=.02)
        ref=copy.deepcopy(actual)
        u=torch.randn(2,4,7,dtype=torch.float64,requires_grad=True)
        y=torch.randn_like(u,requires_grad=True);ur=u.detach().clone().requires_grad_(True);yr=y.detach().clone().requires_grad_(True)
        def explicit(a,prev,out):
            projected=(out-prev)@a.reentry.weight.T
            norm=projected/torch.sqrt(projected.square().mean(-1,keepdim=True)+1e-5)*a.norm.weight
            return prev+a.beta_logits.sigmoid()*norm+a.step_embeddings
        first=actual.stage1.enter(u,y)
        got=actual.stage2.enter(first,first*.9+torch.tanh(first))
        r1=explicit(ref.stage1,ur,yr);want=explicit(ref.stage2,r1,r1*.9+torch.tanh(r1))
        torch.testing.assert_close(got,want,rtol=1e-12,atol=1e-12)
        w=torch.sin(torch.arange(got.numel(),dtype=torch.float64)).reshape_as(got)
        (got*w).sum().backward();(want*w).sum().backward()
        torch.testing.assert_close(u.grad,ur.grad,rtol=1e-11,atol=1e-11)
        torch.testing.assert_close(y.grad,yr.grad,rtol=1e-11,atol=1e-11)
        for n,v in actual.named_parameters():
            torch.testing.assert_close(v.grad,dict(ref.named_parameters())[n].grad,rtol=1e-11,atol=1e-11)


    def test_diagnostics_separate_valid_targets_for_two_stages(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;d.collect_diagnostics=True
        x,mask,p=self.inputs(d);seen={}
        with torch.no_grad():
            d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p,
              observer=lambda k,v:seen.__setitem__(v['stage'],v) if k=='stage_reentry' else None)
        info=d.last_diagnostics
        self.assertEqual((info['attention_calls'],info['ffn_calls'],info['block_calls']),(50,50,50))
        for name,boundary,count in (('stage1',52,17),('stage2',p,7)):
            sub=info['stages'][name]
            self.assertEqual(sub['prefix_width'],boundary);self.assertEqual(sub['valid_target_tokens'],count)
            e=seen[name];value=(e['y1']-e['u1'])[mask[:,boundary:].bool()].square().mean().sqrt()
            self.assertAlmostEqual(sub['delta_rms'],float(value),places=6)
        json.dumps(info)


    def test_both_stage_banks_and_each_independent_reentry_affect_final_output(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        with torch.no_grad():
            base=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p).last_hidden_state.clone()
            targets=[('primary',d.layers[9].self_attn.q_proj.banks['primary'].lora_b),
                ('stage1',d.layers[9].self_attn.q_proj.banks['stage1_loop'].lora_b),
                ('stage2',d.layers[19].self_attn.q_proj.banks['stage2_loop'].lora_b),
                ('beta1',d.adapters.stage1.beta_logits),('beta2',d.adapters.stage2.beta_logits),
                ('W1',d.adapters.stage1.reentry.weight),('W2',d.adapters.stage2.reentry.weight)]
            for name,param in targets:
                old=param.clone()
                try:
                    param.add_(.8 if name.startswith('beta') else torch.randn_like(param)*.1)
                    changed=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p).last_hidden_state
                    self.assertGreater(float((changed-base).abs().max()),1e-6,name)
                finally:param.copy_(old)


    def test_context_exception_invalid_masks_positions_caches_and_geometry(self):
        wrapped,_,_=tiny_bundle(self.tokens);d=wrapped.audio_lm.text_model.model.model
        with self.assertRaises(RuntimeError):
            with adapters.lora_context(d.layers[19],'stage2_loop'):raise RuntimeError('injected')
        wrapped.audit();x,mask,p=self.inputs(d)
        for extras in (dict(position_ids=torch.arange(62)[None].expand(2,-1)),dict(use_cache=True),
                       dict(options_prefix_length=52),dict(past_key_values=object()),dict(num_passes=2)):
            args=dict(inputs_embeds=x,attention_mask=mask,options_prefix_length=p);args.update(extras)
            with self.assertRaises(ValueError):d(**args)
        for index in (0,55,58):
            bad=mask.clone();bad[0,index]=0
            with self.assertRaises(ValueError):d(inputs_embeds=x,attention_mask=bad,options_prefix_length=p)
        d.gradient_checkpointing=True
        with self.assertRaises(ValueError):d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p)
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
        for edit in ({'schema_version': 11}, {'schema_version': 10}, {'schema_version': 9}, {'schema_version': 8}, {'schema_version': 6}, {'route': 'samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v1'},
                     {'route': 'samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1'},
                     {'adapter_config': {}}, {'adapter_config': {**saved['adapter_config'], 'reentry_init': 'zero'}}, {'cursor': [3, 0]}):
            with self.assertRaises(ValueError): checkpoint.validate({**saved, **edit}, wrapped, opt, c)
        for kind in ('frozen', 'bank', 'lr', 'moments', 'gate', 'old_exit'):
            bad = copy.deepcopy(saved)
            if kind == 'frozen':
                n = next(n for n in bad['state_dict'] if n.endswith('.base.weight')); bad['state_dict'][n].add_(1)
            elif kind == 'bank':
                n = next(n for n in bad['state_dict'] if '.stage2_loop.lora_b' in n); del bad['state_dict'][n]
            elif kind == 'lr': bad['optimizer']['param_groups'][0]['lr'] *= 2
            elif kind == 'moments': next(iter(bad['optimizer']['state'].values()))['exp_avg'].fill_(float('nan'))
            elif kind == 'gate':
                n = next(n for n in bad['state_dict'] if n.endswith('.beta_logits'))
                bad['state_dict'][n] = torch.zeros(2,1,16)
            else:
                bad['state_dict']['audio_lm.text_model.model.model.adapters.exit_alpha'] = torch.zeros(1, 1, 16)
            with self.assertRaises(ValueError): checkpoint.validate(bad, wrapped, opt, c)

    def test_real960_gqa_two_ranges_projector_and_reentries_backward(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer,LlamaRotaryEmbedding
        from samsone.models.projectors import NonLinearProjector
        cfg=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=32,
            num_attention_heads=15,num_key_value_heads=5,rope_theta=100000.,attention_dropout=0.)
        cfg._attn_implementation='sdpa';ac=adapters.AdapterConfig();layers=[]
        for physical,stage in ((9,'stage1'),(19,'stage2')):
            layer=LlamaDecoderLayer(cfg,physical).requires_grad_(False)
            for parent,name in adapters.LORA_TARGETS:
                owner=getattr(layer,parent);module=adapters.MultiLoRALinear(getattr(owner,name),ac)
                module.add_loop(stage+'_loop',ac);setattr(owner,name,module)
            layers.append(layer)
        projector=NonLinearProjector(384,960);ad=adapters.StageAdapters(960,ac)
        h=projector(torch.randn(1,50,384),torch.ones(1,50))[0][:,:6]
        rope=LlamaRotaryEmbedding(cfg)(h,torch.arange(6)[None]);mask=torch.ones(1,6,dtype=torch.long)
        for (physical,stage),layer,boundary in zip(((9,'stage1'),(19,'stage2')),layers,(3,5)):
            u1=h[:,boundary:];first=recurrent.PrefixSlot(stage,physical,boundary)
            with adapters.lora_context(layer,'primary'):
                h1=layer(h,attention_mask=recurrent.causal_mask(mask,0,6,h.dtype),position_embeddings=rope,
                    past_key_value=first,cache_position=torch.arange(6))
            u2=getattr(ad,stage).enter(u1,h1[:,boundary:])
            second=recurrent.PrefixSlot(stage,physical,boundary,first.prefix)
            with adapters.lora_context(layer,stage+'_loop'):
                y2=layer(u2,attention_mask=recurrent.causal_mask(mask,boundary,6-boundary,h.dtype),
                    position_embeddings=tuple(v[:,boundary:] for v in rope),past_key_value=second,
                    cache_position=torch.arange(boundary,6))
            h=torch.cat((h1[:,:boundary],y2),1)
        h.square().mean().backward()
        for p in [*projector.parameters(),*ad.parameters()]:self.assertGreater(float(p.grad.abs().sum()),0.)
        for layer in layers:
            for m in layer.modules():
                if isinstance(m,adapters.MultiLoRALinear):
                    self.assertIsNone(m.base.weight.grad)
                    for bank in m.banks.values():self.assertGreater(float(bank.lora_b.grad.abs().sum()),0.)


    def test_split_padding_can_exceed500_but_real_length_guard_and_predictor_mask(self):
        wrapped,batch=self.batch();wrapped.eval()
        batch['question_ids']=torch.full((2,430),6,dtype=torch.long)
        batch['question_lengths']=torch.tensor([430,5])
        batch['suffix_ids']=torch.full((2,440),7,dtype=torch.long)
        batch['suffix_lengths']=torch.tensor([10,440])
        batch['suffix_response']=torch.zeros(2,440,dtype=torch.long)
        for i,n in enumerate((10,440)):
            batch['suffix_ids'][i,n-1:]=0;batch['suffix_response'][i,1:n]=1
        args=wrapped.prepare_inputs(batch)
        self.assertEqual(args['inputs_embeds'].shape[1],922);self.assertEqual(args['options_prefix_length'],482)
        self.assertEqual(args['attention_mask'].sum(-1).tolist(),[492,497])
        bad=copy.deepcopy(batch);bad['suffix_response'][0,0]=1
        with self.assertRaises(ValueError):wrapped.prepare_inputs(bad)
        batch['question_lengths'][1]=9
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
                    command = [sys.executable, "-u", "-B", str(ROOT / "tests/samsone356m_dual_delta_cpu_worker.py"), str(path)]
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
        wrapper = ROOT / "code/RSmol/run_samsone356m_s2_l10_18x2_l20_28x2_delta_3090.sh"
        preview = subprocess.run([bash, str(wrapper), "--check-args"], capture_output=True, text=True)
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertIn("FP32 frozen_base32", preview.stdout)
        self.assertIn("gpus=8", preview.stdout)
        for setting in ("GBS64 micro2 GA4", "other_lr=warmup_1e-6_to_1e-4_then_cosine_1e-5", "frozen_base32", "samsone_356m_model_bf16.ckpt"):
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
        self.assertIn("samsone356m_s2_l10_18x2_l20_28x2_delta.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)


    def test_primary_initialization_and_global_rng_exact_match_delta_reference(self):
        from samsone356m_delta_reentry_fixture import tiny_bundle as reference_bundle
        actual,_,_=tiny_bundle(self.tokens);rng=torch.get_rng_state().clone()
        reference,_,_=reference_bundle(self.tokens)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        other=reference.state_dict()
        for n,v in actual.state_dict().items():
            if '.banks.primary.' in n or not model.trainable_name(n):self.assertTrue(torch.equal(v,other[n]),n)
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
            original=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p).last_hidden_state
            changed=x.clone();changed[~mask.bool()]=1e6
            altered=d(inputs_embeds=changed,attention_mask=mask,options_prefix_length=p).last_hidden_state
        torch.testing.assert_close(original,altered,rtol=0.,atol=0.)
        self.assertEqual(float(original[~mask.bool()].abs().sum()),0.)
        self.assertEqual(json.loads(json.dumps(contract.RECIPE)),contract.RECIPE)


    def test_each_stage_own_cache_readonly_attached_gradients_and_cross_stage_wrong(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d);events=[];stages={}
        def observe(k,v):
            if k=='block':events.append(v)
            if k=='stage_reentry':stages[v['stage']]=v
        got=d(inputs_embeds=x,attention_mask=mask,options_prefix_length=p,observer=observe).last_hidden_state
        index={(v['layer'],v['bank']):v for v in events}
        saved=[]
        for name,begin,end,boundary in (('stage1',9,18,52),('stage2',19,28,p)):
            for i in range(begin,end):
                first=index[i,'primary']['cache'];second=index[i,name+'_loop']['cache']
                self.assertIs(first.prefix,second.prefix);self.assertIsNot(first,second)
                self.assertEqual(first.stage,name);self.assertEqual(second.prefix_length,boundary)
                for v in second.prefix:
                    self.assertTrue(v.requires_grad);self.assertIsNotNone(v.grad_fn)
                grads=torch.autograd.grad(index[i,name+'_loop']['output'].square().sum(),second.prefix,retain_graph=True)
                self.assertTrue(all(float(g.abs().sum())>0 for g in grads))
                saved.append((first.prefix,tuple(v.clone() for v in first.prefix)))
        # Stale KV from another stage at the same range offset is detectably wrong.
        stale=literal_reference(d,x,mask,p,stale_stage2=True)
        self.assertGreater(float((got-stale).abs().max()),1e-5)
        got[:,60].square().sum().backward()
        for pair,old in saved:
            for v,w in zip(pair,old):self.assertTrue(torch.equal(v,w))
        self.assertEqual(len(stages['stage1']['first_caches']),9)
        self.assertEqual(len(stages['stage2']['first_caches']),9)


    def test_detached_cache_negative_controls_for_both_stages(self):
        wrapped,_,_=tiny_bundle(self.tokens);wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model;x,mask,p=self.inputs(d)
        ref=copy.deepcopy(d);xr=x.detach().clone().requires_grad_(True)
        true=literal_reference(d,x,mask,p)
        for stage in ('stage1','stage2'):
            negative=literal_reference(ref,xr,mask,p,detach_stage=stage)
            torch.testing.assert_close(true,negative,rtol=0.,atol=0.)
            w=torch.sin(torch.arange(true.numel())).reshape_as(true)
            left=torch.autograd.grad((true*w).sum(),x,retain_graph=True)[0]
            right=torch.autograd.grad((negative*w).sum(),xr)[0]
            self.assertGreater(float((left-right).abs().max()),1e-5,stage)


    def test_stage2_updates_options_and_answer_predictor_but_freezes_audio_question(self):
        wrapped,batch=self.batch();wrapped.eval();self.perturb(wrapped)
        d=wrapped.audio_lm.text_model.model.model
        args=wrapped.prepare_inputs(batch);labels=args.pop('labels');p=args['options_prefix_length']
        exits={};entries={}
        def observe(k,v):
            if k=='stage_exit':exits[v['stage']]=v
            if k=='stage_reentry':entries[v['stage']]=v
        with torch.no_grad():
            base=d(**args,observer=observe).last_hidden_state
            target=d.layers[27].self_attn.o_proj.banks['stage2_loop'].lora_b
            old=target.clone()
            try:
                target.add_(torch.randn_like(target)*.5)
                changed=d(**args).last_hidden_state
            finally:target.copy_(old)
        self.assertEqual(entries['stage2']['boundary'],p)
        self.assertEqual(entries['stage2']['u1'].shape[1],batch['suffix_ids'].shape[1])
        self.assertGreater(float((base[:,p]-changed[:,p]).abs().max()),1e-5)
        torch.testing.assert_close(base[:,:p],changed[:,:p],rtol=0.,atol=0.)
        for i in range(labels.shape[0]):
            answer_start=int(torch.where(labels[i]!=-100)[0][0])
            self.assertGreater(answer_start-1,p)
            self.assertGreater(float((base[i,answer_start-1]-changed[i,answer_start-1]).abs().max()),1e-5)
        torch.testing.assert_close(exits['stage2']['output'][:,:p],exits['stage2']['prefix_exit'],rtol=0.,atol=0.)
