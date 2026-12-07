"""Independent math, parameter and checkpoint checks for the two isolated routes."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import create_causal_mask

ROOT = Path(__file__).resolve().parents[1]
PARENT = 'samsone356m_s2_l14_25x3_concat_gate'
NAMES = {'rms': 'samsone356m_s2_l14_25x3_delta_rms_reentry',
         'h13': 'samsone356m_s2_l14_25x3_h13_concat_gate'}


class AblationChecks(unittest.TestCase):
    mode = None

    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(781)
        self.name = NAMES[self.mode]
        self.contract = importlib.import_module(self.name + '.contract')
        self.model = importlib.import_module(self.name + '.model')
        self.preflight = importlib.import_module(self.name + '.preflight')
        self.checkpoint = importlib.import_module(self.name + '.checkpoint')
        self.recurrent = importlib.import_module(self.name + '.recurrent')
        self.fixtures = importlib.import_module('test_' + self.name)

    def decoder(self, attention='sdpa'):
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=32,
            vocab_size=31, num_attention_heads=2, num_key_value_heads=1,
            tie_word_embeddings=True, use_cache=False, attention_dropout=0.)
        cfg._attn_implementation = attention
        lm = LlamaForCausalLM(cfg).float().eval()
        native = copy.deepcopy(lm)
        parameters = dict(lm.named_parameters())
        self.recurrent.install(lm)
        for name, p in parameters.items():
            self.assertIs(dict(lm.named_parameters())[name], p)
        self.assertIs(lm.get_input_embeddings().weight, lm.get_output_embeddings().weight)
        with self.assertRaises(ValueError):
            self.recurrent.install(lm)
        return lm, native

    @staticmethod
    def kwargs(lm, x, valid):
        pos = torch.arange(x.shape[1], device=x.device)
        ids = pos.unsqueeze(0)
        mask = create_causal_mask(config=lm.config, input_embeds=x, attention_mask=valid,
            cache_position=pos, past_key_values=None, position_ids=ids)
        return dict(attention_mask=mask, position_ids=ids, past_key_value=None,
                    cache_position=pos, position_embeddings=lm.model.rotary_emb(x, ids))

    @staticmethod
    def blocks(layers, h, kwargs):
        for layer in layers:
            h = layer(h, **kwargs)
        return h

    def extra(self, module, candidate, entry, anchor):
        # Reference uses explicit arithmetic, never the production extra.forward.
        if self.mode == 'rms':
            delta = candidate - entry
            # Keep FP32 operation order consistent with native RMSNorm. The
            # separate FP64 test checks the division-form mathematical formula.
            normalized = delta * torch.rsqrt(delta.square().mean(-1, keepdim=True) + 1e-5)
            return entry + normalized * module.weight
        gate = torch.sigmoid(F.linear(torch.cat((candidate, anchor), -1),
                                      module.linear.weight, module.linear.bias))
        return gate * candidate + (1 - gate) * anchor

    def reference(self, native, x, valid, cores, extras, wrong=False):
        kwargs = self.kwargs(native, x, valid)
        anchor = self.blocks(native.model.layers[:13], x, kwargs)
        h = anchor
        for t in range(3):
            candidate = self.blocks(cores[t], h, kwargs)
            if self.mode == 'rms':
                h = self.extra(extras[min(t, 1)], candidate, h, anchor) if t < 2 or wrong else candidate
            else:
                h = self.extra(extras[t], candidate, h, h if wrong else anchor)
        h = self.blocks(native.model.layers[25:], h, kwargs)
        return native.lm_head(native.model.norm(h))

    def extra_module(self, lm):
        return lm.model.reentry_norm if self.mode == 'rms' else lm.model.shared_gate

    def perturb(self, extra):
        with torch.no_grad():
            if self.mode == 'rms':
                extra.weight.uniform_(.6, 1.4)
            else:
                extra.linear.weight.normal_(std=.07)
                extra.linear.bias.uniform_(-1.8, -.2)

    def test_layer_trajectory_extra_positions_and_native_parameter_identity(self):
        lm, native = self.decoder()
        trace, calls, norms, refs, anchors = [], [], [], [], []
        handles = [layer.register_forward_hook(lambda _m, _a, _o, i=i: trace.append(i))
                   for i, layer in enumerate(lm.model.layers)]
        def observe(_m, values, output):
            calls.append(len(trace))
            refs.append(values)
        handles += [self.extra_module(lm).register_forward_hook(observe),
                    lm.model.norm.register_forward_hook(lambda *_: norms.append(1)),
                    lm.model.layers[12].register_forward_hook(lambda _m, _a, o: anchors.append(o))]
        try:
            lm(inputs_embeds=torch.randn(2, 7, 16))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(trace, list(range(13)) + list(range(13, 25))*3 + list(range(25, 32)))
        self.assertEqual(calls, [25, 37] if self.mode == 'rms' else [25, 37, 49])
        self.assertEqual(norms, [1])
        self.assertEqual(len({id(layer) for layer in lm.model.layers}), 32)
        self.assertEqual([layer.self_attn.layer_idx for layer in lm.model.layers], list(range(32)))
        for name, p in native.state_dict().items():
            self.assertTrue(torch.equal(p, lm.state_dict()[name]), name)
        if self.mode == 'rms':
            self.assertFalse(hasattr(lm.model, 'shared_gate'))
        else:
            self.assertTrue(all(values[1] is anchors[0] for values in refs))
            self.assertTrue(anchors[0].requires_grad)

    def test_eager_sdpa_full_formula_with_nontrivial_parameters_padding_and_no_state_carry(self):
        for attention in ('eager', 'sdpa'):
            lm, native = self.decoder(attention)
            extra = self.extra_module(lm)
            self.perturb(extra)
            for length in (5, 11):
                x = torch.randn(2, length, 16)
                valid = torch.ones(2, length, dtype=torch.long)
                valid[1, -2:] = 0
                with torch.no_grad():
                    expected = self.reference(native, x, valid, [native.model.layers[13:25]]*3, [extra]*3)
                    actual = lm(inputs_embeds=x, attention_mask=valid).logits
                    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
                    wrong = self.reference(native, x, valid, [native.model.layers[13:25]]*3, [extra]*3, wrong=True)
                    self.assertGreater(float((actual - wrong).abs().max()), 1e-6)
                    lm(inputs_embeds=torch.randn_like(x), attention_mask=valid)
                    self.assertTrue(torch.equal(actual, lm(inputs_embeds=x, attention_mask=valid).logits))

    def test_shared_gradients_equal_independent_unrolled_sum_and_anchor_gradient(self):
        for attention in ('eager', 'sdpa'):
            lm, native = self.decoder(attention)
            extra = self.extra_module(lm)
            self.perturb(extra)
            cores = [copy.deepcopy(native.model.layers[13:25]) for _ in range(3)]
            extras = [copy.deepcopy(extra) for _ in range(2 if self.mode == 'rms' else 3)]
            x = torch.randn(2, 7, 16, requires_grad=True)
            ref_x = x.detach().clone().requires_grad_(True)
            valid = torch.tensor([[1]*7, [1]*5 + [0]*2])
            anchor_outputs = []
            def retain(_m, _a, o):
                o.retain_grad()
                anchor_outputs.append(o)
            handle = lm.model.layers[12].register_forward_hook(retain)
            try:
                actual = lm(inputs_embeds=x, attention_mask=valid).logits
            finally:
                handle.remove()
            expected = self.reference(native, ref_x, valid, cores, extras)
            objective = torch.randn_like(actual)
            (actual * objective).mean().backward()
            (expected * objective).mean().backward()
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
            torch.testing.assert_close(x.grad, ref_x.grad, rtol=3e-5, atol=2e-8)
            self.assertGreater(float(anchor_outputs[0].grad.norm()), 0)
            for i, layer in enumerate(lm.model.layers[13:25]):
                for name, p in layer.named_parameters():
                    summed = sum(dict(core[i].named_parameters())[name].grad for core in cores)
                    torch.testing.assert_close(p.grad, summed, rtol=3e-5, atol=2e-8, msg=name)
            for name, p in extra.named_parameters():
                summed = sum(dict(e.named_parameters())[name].grad for e in extras)
                torch.testing.assert_close(p.grad, summed, rtol=3e-5, atol=2e-8, msg=name)
                self.assertGreater(float(p.grad.norm()), 0)
            # Prelude and coda gradients include all reused-anchor/reentry paths.
            for i in (*range(13), *range(25, 32)):
                for name, p in lm.model.layers[i].named_parameters():
                    torch.testing.assert_close(p.grad, dict(native.model.layers[i].named_parameters())[name].grad,
                                               rtol=3e-5, atol=2e-8, msg=f'{i}.{name}')

    def test_initialization_rng_and_fp64_local_math_gradients(self):
        state = torch.get_rng_state().clone()
        extra = (self.recurrent.SharedResidualRMSNorm(960) if self.mode == 'rms'
                 else self.recurrent.SharedChannelGate(960))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        if self.mode == 'rms':
            self.assertEqual(sum(p.numel() for p in extra.parameters()), 960)
            self.assertTrue(torch.equal(extra.weight, torch.ones(960)))
            self.assertEqual(extra.eps, 1e-5)
            extra = self.recurrent.SharedResidualRMSNorm(4).double()
            with torch.no_grad():
                extra.weight.copy_(torch.tensor([.4, 1.1, 1.7, .8], dtype=torch.float64))
            x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
            x_ref = x.detach().clone().requires_grad_()
            w_ref = extra.weight.detach().clone().requires_grad_()
            actual = extra(x)
            expected = x_ref * w_ref / torch.sqrt((x_ref*x_ref).sum(-1, keepdim=True)/4 + 1e-5)
            torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
            actual.square().sum().backward()
            expected.square().sum().backward()
            torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(extra.weight.grad, w_ref.grad, atol=1e-12, rtol=1e-12)
        else:
            self.assertEqual(sum(p.numel() for p in extra.parameters()), 1844160)
            self.assertTrue(torch.equal(extra.linear.weight, torch.zeros(960, 1920)))
            self.assertTrue(torch.equal(extra.linear.bias, torch.full((960,), -2.)))
            candidate, anchor = torch.randn(1, 3, 960), torch.randn(1, 3, 960)
            gate = torch.sigmoid(torch.tensor(-2.))
            self.assertTrue(torch.equal(extra(candidate, anchor), gate*candidate + (1-gate)*anchor))

    def test_causal_padding_and_training_cache_policy(self):
        lm, _ = self.decoder()
        x = torch.randn(2, 11, 16)
        valid = torch.tensor([[1]*11, [1]*7+[0]*4])
        with torch.no_grad():
            output = lm(inputs_embeds=x, attention_mask=valid).logits
            altered = x.clone(); altered[:, 8:] += 30
            self.assertTrue(torch.equal(output[:, :8], lm(inputs_embeds=altered, attention_mask=valid).logits[:, :8]))
            altered = x.clone(); altered[1, 7:] += 30
            self.assertTrue(torch.equal(output[1, :7], lm(inputs_embeds=altered, attention_mask=valid).logits[1, :7]))
        with self.assertRaises(ValueError):
            lm(inputs_embeds=x, use_cache=True)
        lm.model.gradient_checkpointing = True
        with self.assertRaises(ValueError):
            lm(inputs_embeds=x)

    def test_full_production_meta_inventory_and_unique_optimizer_groups(self):
        with torch.device('meta'):
            native, _, _ = self.fixtures.tiny_bundle(self.contract.PACKAGE / 'assets/smollm2-360m', width=960, wrap=False)
            native.requires_grad_(False)
            native.projector.requires_grad_(True)
            native.text_model.requires_grad_(True)
            native.text_model.embedding_layer.weight.requires_grad_(False)
            native.text_model.model.config.use_cache = False
            native.text_model.model.set_decoder(self.recurrent.RecurrentDecoder(native.text_model.model.model))
            wrapped = self.model.TrainingModel.__new__(self.model.TrainingModel)
            torch.nn.Module.__init__(wrapped)
            wrapped.audio_lm = native
            wrapped.train()
        counts = wrapped.audit()
        role = 'reentry' if self.mode == 'rms' else 'gate'
        self.assertEqual(counts['projector'], 1292160)
        self.assertEqual(counts['lm'], 314635200)
        self.assertEqual(counts[role], 960 if self.mode == 'rms' else 1844160)
        self.assertEqual(sum(counts[k] for k in ('projector', 'lm', role)),
                         315928320 if self.mode == 'rms' else 317771520)
        optimizer = self.preflight.build_optimizer(wrapped, self.contract.geometry(272824))
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in wrapped.parameters() if p.requires_grad})
        for group in optimizer.param_groups:
            self.assertTrue(all(self.model.parameter_group(n) == group['lr_group']
                for n, p in wrapped.named_parameters() if id(p) in {id(q) for q in group['params']}))

    def test_real960_gqa_projector_three_core_uses_and_extra_backward(self):
        from samsone.models.projectors import NonLinearProjector
        cfg = LlamaConfig(hidden_size=960, intermediate_size=2560, num_hidden_layers=2,
            num_attention_heads=15, num_key_value_heads=5, vocab_size=31, use_cache=False)
        cfg._attn_implementation = 'sdpa'
        lm = LlamaForCausalLM(cfg).float().eval()
        projector = NonLinearProjector(384, 960).float().eval()
        extra = (self.recurrent.SharedResidualRMSNorm(960) if self.mode == 'rms'
                 else self.recurrent.SharedChannelGate(960))
        anchor, _ = projector(torch.randn(1, 3, 384), torch.ones(1, 3, dtype=torch.long))
        kwargs = self.kwargs(lm, anchor, torch.ones(1, 3, dtype=torch.long))
        h = anchor
        for t in range(3):
            candidate = self.blocks(lm.model.layers, h, kwargs)
            h = self.extra(extra, candidate, h, anchor) if self.mode == 'h13' or t < 2 else candidate
        lm.lm_head(lm.model.norm(h)).square().mean().backward()
        self.assertEqual(lm.model.layers[0].self_attn.k_proj.out_features, 320)
        for p in (*extra.parameters(), *projector.parameters(), *lm.model.layers.parameters()):
            self.assertIsNotNone(p.grad)
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(float(p.grad.norm()), 0)

    def test_parent_bytes_and_copied_data_assets_training_update_math(self):
        parent = json.loads((self.contract.PACKAGE / 'parent_sources.json').read_text())
        for path, digest in parent['sources_bytes_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest, path)
        package = ROOT / 'code/RSmol' / PARENT
        for name in ('initialization.py', 'data.py', 'native_text.py', 'native_preprocessing.py',
                     'native_sources.json', 'native_template.json', 'upstream_assets.json', 'train.py', 'preflight.py'):
            expected = (package / name).read_bytes().replace(b'\r\n', b'\n').replace(PARENT.encode(), self.name.encode())
            self.assertEqual((self.contract.PACKAGE / name).read_bytes(), expected, name)
        for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json'):
            self.assertEqual((self.contract.PACKAGE / 'assets/smollm2-360m' / name).read_bytes(),
                             (package / 'assets/smollm2-360m' / name).read_bytes())
        self.assertNotEqual(self.contract.ROUTE, importlib.import_module(PARENT + '.contract').ROUTE)

    def test_all_production_lr_positions_and_base_recipe_match(self):
        original = importlib.import_module(PARENT + '.contract')
        special = 'reentry' if self.mode == 'rms' else 'gate'
        for key in original.RECIPE.keys() - {'route', 'recurrence', 'lr_groups'}:
            self.assertEqual(self.contract.RECIPE[key], original.RECIPE[key], key)
        g = self.contract.geometry(272824)
        self.assertEqual(g, original.geometry(272824))
        for i in range(g['total_steps']):
            self.assertEqual(self.contract.lr_at(i, g), original.lr_at(i, g))
            self.assertEqual(self.contract.lr_at(i, g, special), original.lr_at(i, g, 'gate'))

    def test_checkpoint_math_identity_and_other_route_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            tokens = Path(temp) / 'tokens'
            self.fixtures.tokenizer_files(tokens)
            wrapped, _, _ = self.fixtures.tiny_bundle(tokens)
            g = self.contract.geometry(2, 1, 1, 1)
            optimizer = self.preflight.build_optimizer(wrapped, g)
            for p in wrapped.parameters():
                if p.requires_grad:
                    p.grad = torch.ones_like(p)
            optimizer.step()
            for group in optimizer.param_groups:
                group['lr'] = self.contract.lr_at(1, g, group['lr_group'])
            contract = {'recipe': self.contract.RECIPE, 'geometry': g}
            saved = self.checkpoint.payload(wrapped, optimizer, contract, 1,
                [self.checkpoint.rng_state(torch.device('cpu'))], self.model.frozen_digest(wrapped))
            self.checkpoint.validate(saved, wrapped, optimizer, contract)
            for key, value in (('schema_version', 2), ('route', original_route()), ('recurrence', {})):
                with self.assertRaises(ValueError):
                    self.checkpoint.validate({**saved, key: value}, wrapped, optimizer, contract)
            for other in (PARENT, *[n for n in NAMES.values() if n != self.name and (ROOT/'code/RSmol'/n).is_dir()]):
                other_checkpoint = importlib.import_module(other + '.checkpoint')
                with self.assertRaises(ValueError):
                    other_checkpoint.validate(saved, wrapped, optimizer, contract)
                # Shape-identical H13 gates must still reject the original formula,
                # even if someone only edits the route/schema envelope.
                broken = copy.deepcopy(saved)
                broken['recurrence'] = importlib.import_module(other + '.contract').RECIPE['recurrence']
                with self.assertRaises(ValueError):
                    self.checkpoint.validate(broken, wrapped, optimizer, contract)


def original_route():
    return importlib.import_module(PARENT + '.contract').ROUTE


def suite(mode):
    cls = type(('DeltaRMS' if mode == 'rms' else 'FixedH13') + 'Checks', (AblationChecks,), {'mode': mode})
    return unittest.defaultTestLoader.loadTestsFromTestCase(cls)
