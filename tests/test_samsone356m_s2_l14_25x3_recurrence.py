"""Independent unrolled gradients, native masks and two-group recurrence checks."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import create_causal_mask

from samsone356m_s2_l14_25x3_concat_gate import contract, model, preflight, checkpoint
from samsone356m_s2_l14_25x3_concat_gate.recurrent import SharedChannelGate, install
from test_samsone356m_s2_l14_25x3_concat_gate import TrainingTests, tiny_bundle


class RecurrenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def decoder(self, attention="sdpa"):
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=32,
            vocab_size=31, num_attention_heads=2, num_key_value_heads=1,
            tie_word_embeddings=True, use_cache=False, attention_dropout=0.)
        cfg._attn_implementation = attention
        lm = LlamaForCausalLM(cfg).float().eval()
        native = copy.deepcopy(lm)
        original = dict(lm.named_parameters())
        install(lm)
        for name, parameter in original.items():
            self.assertIs(dict(lm.named_parameters())[name], parameter)
        return lm, native

    @staticmethod
    def setup_mask(native, x, validity):
        pos = torch.arange(x.shape[1])
        mask = create_causal_mask(config=native.config, input_embeds=x, attention_mask=validity,
            cache_position=pos, past_key_values=None, position_ids=pos.unsqueeze(0))
        return dict(attention_mask=mask, position_ids=pos.unsqueeze(0), past_key_value=None,
                    cache_position=pos, position_embeddings=native.model.rotary_emb(x, pos.unsqueeze(0)))

    @staticmethod
    def blocks(layers, hidden, kwargs):
        for layer in layers:
            hidden = layer(hidden, **kwargs)
        return hidden

    def test_exact_32_physical_56_calls_and_gate_positions(self):
        expected = tuple(range(13)) + tuple(range(13,25))*3 + tuple(range(25,32))
        self.assertEqual(contract.SCHEDULE, expected)
        self.assertEqual(contract.RECIPE["recurrence"]["layers_one_based"], list(range(14,26)))
        lm, native = self.decoder()
        trace, gates, norms = [], [], []
        handles = [layer.register_forward_pre_hook(lambda m,a,i=i: trace.append(i)) for i,layer in enumerate(lm.model.layers)]
        handles += [lm.model.shared_gate.register_forward_hook(lambda *args: gates.append(len(trace))),
                    lm.model.norm.register_forward_hook(lambda *args: norms.append(1))]
        try:
            with torch.no_grad(): lm(inputs_embeds=torch.randn(1,5,16))
        finally:
            for handle in handles: handle.remove()
        self.assertEqual(trace,list(expected))
        self.assertEqual(gates,[25,37,49])
        self.assertEqual(norms,[1])
        self.assertEqual(len({id(p) for p in lm.model.layers}),32)
        self.assertEqual([p.self_attn.layer_idx for p in lm.model.layers],list(range(32)))
        for i in range(32): self.assertEqual(trace.count(i),3 if 13<=i<25 else 1)
        for name,value in native.state_dict().items(): self.assertTrue(torch.equal(value,lm.state_dict()[name]),name)
        self.assertIs(lm.get_input_embeddings().weight,lm.get_output_embeddings().weight)
        with self.assertRaises(ValueError): install(lm)

    def test_production_gate_960_initialization_formula_and_rng(self):
        before=torch.get_rng_state().clone()
        gate=SharedChannelGate(960)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(gate.linear.weight.shape,(960,1920))
        self.assertEqual(sum(p.numel() for p in gate.parameters()),1844160)
        self.assertTrue(torch.equal(gate.linear.weight,torch.zeros(960,1920)))
        self.assertTrue(torch.equal(gate.linear.bias,torch.full((960,),-2.)))
        a,b=torch.randn(2,4,960),torch.randn(2,4,960)
        g=torch.sigmoid(torch.tensor(-2.))
        self.assertTrue(torch.equal(gate(a,b),g*a+(1-g)*b))

    def test_eager_sdpa_nonzero_gate_independent_full_recurrence_and_no_carry(self):
        for attention in ("eager","sdpa"):
            lm,native=self.decoder(attention)
            gate=lm.model.shared_gate
            with torch.no_grad():
                gate.linear.weight.normal_(std=.04)
                gate.linear.bias.uniform_(-2.,0.)
            for length in (3,11):
                x=torch.randn(2,length,16)
                mask=torch.ones(2,length,dtype=torch.long);mask[1,-2:]=0
                kwargs=self.setup_mask(native,x,mask)
                with torch.no_grad():
                    h=self.blocks(native.model.layers[:13],x,kwargs)
                    for _ in range(3):
                        previous=h
                        candidate=self.blocks(native.model.layers[13:25],h,kwargs)
                        g=torch.sigmoid(torch.nn.functional.linear(torch.cat((candidate,previous),-1),gate.linear.weight,gate.linear.bias))
                        h=g*candidate+(1-g)*previous
                    h=self.blocks(native.model.layers[25:],h,kwargs)
                    expected=native.lm_head(native.model.norm(h))
                    actual=lm(inputs_embeds=x,attention_mask=mask).logits
                    self.assertTrue(torch.equal(expected,actual),attention)
                    lm(inputs_embeds=torch.randn_like(x),attention_mask=mask)
                    self.assertTrue(torch.equal(actual,lm(inputs_embeds=x,attention_mask=mask).logits))

    def test_shared_parameter_gradients_equal_sum_of_three_independent_uses(self):
        for attention in ("eager","sdpa"):
            lm,native=self.decoder(attention)
            with torch.no_grad():
                lm.model.shared_gate.linear.weight.normal_(std=.03)
                lm.model.shared_gate.linear.bias.uniform_(-2.,-.5)
            cores=[copy.deepcopy(native.model.layers[13:25]) for _ in range(3)]
            gates=[copy.deepcopy(lm.model.shared_gate) for _ in range(3)]
            x=torch.randn(2,7,16,requires_grad=True)
            reference_x=x.detach().clone().requires_grad_(True)
            validity=torch.tensor([[1]*7,[1]*5+[0]*2])
            actual=lm(inputs_embeds=x,attention_mask=validity).logits
            kwargs=self.setup_mask(native,reference_x,validity)
            h=self.blocks(native.model.layers[:13],reference_x,kwargs)
            for core,gate in zip(cores,gates):
                previous=h
                h=gate(self.blocks(core,h,kwargs),previous)
            expected=native.lm_head(native.model.norm(self.blocks(native.model.layers[25:],h,kwargs)))
            self.assertTrue(torch.equal(actual,expected))
            actual.square().mean().backward()
            expected.square().mean().backward()
            torch.testing.assert_close(x.grad,reference_x.grad,rtol=2e-5,atol=1e-8)
            for index,layer in enumerate(lm.model.layers[13:25]):
                for name,p in layer.named_parameters():
                    summed=sum(dict(core[index].named_parameters())[name].grad for core in cores)
                    self.assertGreater(float(summed.norm()),0,name)
                    torch.testing.assert_close(p.grad,summed,rtol=2e-5,atol=1e-8)
            for name,p in lm.model.shared_gate.named_parameters():
                summed=sum(dict(gate.named_parameters())[name].grad for gate in gates)
                torch.testing.assert_close(p.grad,summed,rtol=2e-5,atol=1e-8)
                self.assertGreater(float((p.grad-summed/3).norm()),float(p.grad.norm())*.5)

    def test_native_padding_causal_future_and_cache_policy(self):
        lm,_=self.decoder()
        x=torch.randn(2,11,16);mask=torch.tensor([[1]*11,[1]*7+[0]*4])
        with torch.no_grad():
            baseline=lm(inputs_embeds=x,attention_mask=mask).logits
            altered=x.clone();altered[:,8:]+=30
            self.assertTrue(torch.equal(baseline[:,:8],lm(inputs_embeds=altered,attention_mask=mask).logits[:,:8]))
            altered=x.clone();altered[1,7:]+=30
            self.assertTrue(torch.equal(baseline[1,:7],lm(inputs_embeds=altered,attention_mask=mask).logits[1,:7]))
        with self.assertRaises(ValueError): lm(inputs_embeds=x,use_cache=True)
        lm.model.gradient_checkpointing=True
        with self.assertRaises(ValueError): lm(inputs_embeds=x)

    def test_real_960_width_15_5_gqa_projector_and_three_gate_backward(self):
        from samsone.models.projectors import NonLinearProjector
        cfg=LlamaConfig(hidden_size=960,intermediate_size=2560,num_hidden_layers=2,
            num_attention_heads=15,num_key_value_heads=5,vocab_size=31,use_cache=False)
        cfg._attn_implementation='sdpa'
        lm=LlamaForCausalLM(cfg).float().eval()
        projector=NonLinearProjector(384,960).float().eval()
        gate=SharedChannelGate(960)
        x,_=projector(torch.randn(1,3,384),torch.ones(1,3,dtype=torch.long))
        kwargs=self.setup_mask(lm,x,torch.ones(1,3,dtype=torch.long))
        h=x
        for _ in range(3):
            previous=h
            h=gate(self.blocks(lm.model.layers,h,kwargs),previous)
        lm.lm_head(lm.model.norm(h)).square().mean().backward()
        self.assertEqual(lm.model.layers[0].self_attn.k_proj.out_features,320)
        for p in (*gate.parameters(),*projector.parameters()):
            self.assertIsNotNone(p.grad)
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(float(p.grad.norm()),0)

    def test_all_12789_lr_positions_independent_group_endpoints(self):
        import math
        g=contract.geometry(272824)
        self.assertEqual(g["total_steps"],12789)
        for name,limits in contract.LR_GROUPS.items():
            for completed in range(g["total_steps"]):
                if completed<640:
                    expected=limits["min_lr"]+(limits["max_lr"]-limits["min_lr"])*completed/639
                else:
                    expected=limits["min_lr"]+(limits["max_lr"]-limits["min_lr"])*.5*(1+math.cos(math.pi*(completed-639)/(12789-640)))
                self.assertAlmostEqual(contract.lr_at(completed,g,name),expected,places=18)
            self.assertEqual(contract.lr_at(0,g,name),limits["min_lr"])
            self.assertEqual(contract.lr_at(639,g,name),limits["max_lr"])
            self.assertEqual(contract.lr_at(12788,g,name),limits["min_lr"])
        self.assertEqual(contract.lr_at(639,g,"gate")/contract.lr_at(639,g),4)
        self.assertEqual(contract.lr_at(12788,g,"gate")/contract.lr_at(12788,g),2)
        for i in range(32):
            self.assertEqual(model.parameter_group(f"audio_lm.text_model.model.model.layers.{i}.mlp.gate_proj.weight"),"other")

    def test_base_recipe_data_constructor_and_update_math_preserved(self):
        from samsone356m_s2_full_finetune import contract as base, train as base_train
        from samsone356m_s2_l14_25x3_concat_gate import train
        for key,value in base.RECIPE.items():
            if key not in ('route','world_size','accumulation'):
                self.assertEqual(contract.RECIPE[key],value,key)
        self.assertEqual((contract.RECIPE['world_size'],contract.RECIPE['microbatch'],contract.RECIPE['accumulation']),(4,2,8))
        self.assertEqual(contract.GLOBAL_BATCH,base.GLOBAL_BATCH)
        for name in ('data.py','initialization.py','staging.py','native_text.py','native_preprocessing.py','native_template.json','native_sources.json','upstream_assets.json'):
            self.assertEqual((base.PACKAGE/name).read_bytes(),(contract.PACKAGE/name).read_bytes(),name)
        for name in ('optimizer_update','update_indices','epoch_order'):
            import inspect
            self.assertEqual(ast.dump(ast.parse(inspect.getsource(getattr(train,name)))),
                             ast.dump(ast.parse(inspect.getsource(getattr(base_train,name)))))
        parent=json.loads((contract.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
        root=contract.ROOT.parents[1]
        for name,expected in parent['sources_lf_sha256'].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),expected,name)


class GroupedTrainingTests(TrainingTests):
    def test_all_39_core_gate_outputs_and_two_unique_optimizer_groups(self):
        wrapped,batch=self.batch()
        optimizer=preflight.build_optimizer(wrapped,contract.geometry(12800))
        groups={g['lr_group']:{id(p) for p in g['params']} for g in optimizer.param_groups}
        self.assertEqual(set(groups),{'gate','other'})
        self.assertFalse(groups['gate'] & groups['other'])
        for name,p in wrapped.named_parameters():
            self.assertEqual(id(p) in (groups['gate']|groups['other']),p.requires_grad)
            if p.requires_grad:self.assertIn(id(p),groups[model.parameter_group(name)])
        retained=[]
        def capture(module,values,output):
            output.retain_grad();retained.append(output)
        decoder=wrapped.audio_lm.text_model.model.model
        handles=[layer.register_forward_hook(capture) for layer in decoder.layers[13:25]]
        handles += [decoder.shared_gate.register_forward_hook(capture)]
        try:
            wrapped(batch).backward()
            self.assertEqual(len(retained),39)
            self.assertTrue(all(x.grad is not None and bool(torch.isfinite(x.grad).all()) and float(x.grad.norm())>0 for x in retained))
        finally:
            for handle in handles:handle.remove()
            retained.clear()
        self.assertTrue(all(v>0 for v in model.gradient_audit(wrapped,detailed=True)['roles'].values()))
        frozen=model.frozen_digest(wrapped)
        optimizer.step()
        self.assertEqual(frozen,model.frozen_digest(wrapped))

    def test_grouped_checkpoint_rejects_missing_gate_wrong_groups_and_other_route(self):
        wrapped,batch=self.batch();g=contract.geometry(1000,1,1,1)
        optimizer=preflight.build_optimizer(wrapped,g)
        wrapped(batch).backward();optimizer.step()
        for group in optimizer.param_groups:group['lr']=contract.lr_at(1,g,group['lr_group'])
        c={'geometry':g,'recipe':contract.RECIPE}
        value=checkpoint.payload(wrapped,optimizer,c,1,[checkpoint.rng_state(torch.device('cpu'))],model.frozen_digest(wrapped))
        checkpoint.validate(value,wrapped,optimizer,c)
        gate='audio_lm.text_model.model.model.shared_gate.linear.weight'
        changes=(lambda v:v.update(schema_version=1),lambda v:v.update(route='samsone356m_s2_full'),
            lambda v:v['state_dict'].pop(gate), lambda v:v['optimizer']['param_groups'][0].update(lr_group='other'),
            lambda v:v['scheduler']['next_lr_by_group'].update(gate=.1),
            lambda v:v['contract']['recipe']['recurrence'].update(passes=2),
            lambda v:v['contract']['recipe'].update(world_size=8,accumulation=4))
        for change in changes:
            broken=copy.deepcopy(value);change(broken)
            with self.assertRaises(ValueError):checkpoint.validate(broken,wrapped,optimizer,c)


def load_tests(loader, tests, pattern):
    suite=loader.loadTestsFromTestCase(RecurrenceTests)
    for name in ('test_all_39_core_gate_outputs_and_two_unique_optimizer_groups',
                 'test_grouped_checkpoint_rejects_missing_gate_wrong_groups_and_other_route'):
        suite.addTest(GroupedTrainingTests(name))
    return suite
