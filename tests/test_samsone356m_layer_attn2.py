"""Layer-local attention2 math/gradients, original positions and exact DDP resume."""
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
from samsone356m_layer_attn2_fixture import tiny_bundle, tokenizer_files
from samsone356m_s2_training_fixture import training_fixture
from samsone356m_s2_layer_attn2_suffix_kv_gate_m2 import adapters, checkpoint, contract, data, model, preflight, recurrent, train, staging
ROOT = Path(__file__).resolve().parents[1]
LAST_RESUME_COMPARISONS = []


def literal_reference(decoder, inputs, attention):
    """Independent full32 effective matrices, explicit RoPE/softmax and gates."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    positions = (attention.long().cumsum(-1)-1).clamp_min(0)
    width, batch = inputs.shape[1], inputs.shape[0]
    cos, sin = decoder.rotary_emb(inputs, positions)
    visible = torch.tensor([[[bool(attention[b, k]) and k <= q if bool(attention[b, q]) else k == q
        for k in range(width)] for q in range(width)] for b in range(batch)], device=inputs.device)

    def norm(module, x):
        return x * (x.square().mean(-1, keepdim=True)+module.variance_epsilon).rsqrt() * module.weight

    def project(module, x, bank='primary'):
        weights = module.banks[bank]
        return F.linear(x, module.base.weight, module.base.bias) + F.linear(
            F.linear(x, weights.lora_a), weights.lora_b)*weights.scale

    def attention_output(layer, x, bank, start, prefix=None):
        att, length = layer.self_attn, x.shape[1]
        d = att.head_dim
        q = project(att.q_proj, x, bank).view(batch, length, -1, d).transpose(1, 2)
        k = project(att.k_proj, x, bank).view(batch, length, -1, d).transpose(1, 2)
        v = project(att.v_proj, x, bank).view(batch, length, -1, d).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos[:, start:start+length], sin[:, start:start+length])
        original_kv = k, v
        if prefix is not None:
            k, v = torch.cat((prefix[0], k), -2), torch.cat((prefix[1], v), -2)
        k = k.repeat_interleave(q.shape[1]//k.shape[1], dim=1)
        v = v.repeat_interleave(q.shape[1]//v.shape[1], dim=1)
        probability = ((q @ k.transpose(-1, -2))*d**-.5).masked_fill(
            ~visible[:, None, start:start+length], float('-inf')).softmax(-1)
        output = project(att.o_proj, (probability @ v).transpose(1, 2).reshape_as(x), bank)
        return output, original_kv

    h = inputs * attention[:, :, None]
    # Fixed selection independently spelled out instead of importing schedule.
    selected = {9, 12, 13, 14, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}
    p = 5
    for i, layer in enumerate(decoder.layers):
        first_attention, (k, v) = attention_output(layer, norm(layer.input_layernorm, h), 'primary', 0)
        z = (h + first_attention) * attention[:, :, None]
        if i in selected:
            extra, _ = attention_output(layer, norm(layer.input_layernorm, z[:, p:]), 'attn_t2', p,
                                       (k[:, :, :p], v[:, :, :p]))
            suffix = (z[:, p:] + torch.sigmoid(decoder.attention_gate_logits[str(i)])*extra) * attention[:, p:, None]
            z = torch.cat((z[:, :p], suffix), 1)
        u = norm(layer.post_attention_layernorm, z)
        mlp = layer.mlp
        h = (z + project(mlp.down_proj, F.silu(project(mlp.gate_proj, u))*project(mlp.up_proj, u))) * attention[:, :, None]
    return norm(decoder.norm, h) * attention[:, :, None]


class LayerAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='samsone-layer-attn2-')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.tokens = self.folder/'tokenizer'
        tokenizer_files(self.tokens)

    def batch(self, attention='sdpa'):
        f = training_fixture(self.folder/'data', 2)
        index = data.build_index(f.output, self.tokens, self.folder/'cache')
        records = data.Records(index); self.addCleanup(records.close)
        wrapped, instance, _ = tiny_bundle(self.tokens, attention=attention)
        dataset = data.AudioDataset(records, instance)
        return wrapped, data.collate([dataset[0], dataset[1]], instance.model.text_model.tokenizer)

    @staticmethod
    def perturb(wrapped):
        with torch.no_grad():
            for n, p in wrapped.named_parameters():
                if n.endswith('.lora_b'): p.normal_(std=.01)

    @staticmethod
    def inputs(decoder):
        torch.manual_seed(112)
        x = torch.randn(2, 10, decoder.config.hidden_size, requires_grad=True)
        mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1, 0, 0]])
        return x, mask, 5

    def test_production_meta_inventory_unique_optimizer_attention_only(self):
        with torch.device('meta'):
            wrapped, _, _ = tiny_bundle(self.tokens, width=960, production=True)
        self.assertEqual(wrapped.audit()['trainable_total'], 10862400)
        self.assertEqual(adapters.expected_parameters(),
            dict(primary_lora=8683520, second_attention_lora=870400, attention_gates=16320))
        d = wrapped.audio_lm.text_model.model.model
        self.assertEqual(contract.LOOP_LAYERS, (9,12,13,14,16,17,18,21,22,23,24,25,26,27,28,29,30))
        self.assertEqual(len(d.attention_gate_logits), 17)
        self.assertFalse(any(any(k in n for k in ('reentry', 'beta_logits', 'step_embeddings', 'exit_alpha'))
                             for n in wrapped.state_dict()))
        opt = preflight.build_optimizer(wrapped, contract.geometry(272824))
        ids = [id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & wrapped._frozen_original_parameter_ids)
        self.assertTrue(wrapped._projector_parameter_ids.issubset(set(ids)))
        self.assertEqual([g['weight_decay'] for g in opt.param_groups], [.01, 0., .01, 0.])
        self.assertEqual([g['lr_group'] for g in opt.param_groups], ['projector', 'projector_no_decay', 'other', 'no_decay'])
        for i, layer in enumerate(d.layers):
            for parent, name in adapters.LORA_TARGETS:
                banks = set(getattr(getattr(layer, parent), name).banks)
                self.assertEqual(banks, {'primary','attn_t2'} if i in contract.LOOP_LAYERS and parent == 'self_attn' else {'primary'})


    def test_primary_initialization_exactly_matches_baseline_including_rng(self):
        from samsone356m_singlepass_lora_fixture import tiny_bundle as reference_bundle
        from samsone356m_s2_singlepass_lora_baseline.model import TrainingModel as ReferenceModel
        from samsone356m_s2_singlepass_lora_baseline.adapters import AdapterConfig as ReferenceConfig
        from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as native_bundle
        actual, _, _ = tiny_bundle(self.tokens)
        actual_rng = torch.get_rng_state().clone()
        reference, _, _ = reference_bundle(self.tokens)
        self.assertTrue(torch.equal(actual_rng, torch.get_rng_state()))
        self.assertEqual(model.primary_digest(actual), model.primary_digest(reference))
        for name, value in reference.state_dict().items():
            self.assertTrue(torch.equal(value, actual.state_dict()[name]), name)
        # Actual production ranks with small hidden geometry.
        native, _, _ = native_bundle(self.tokens, width=16, wrap=False)
        state = torch.get_rng_state().clone()
        ref = ReferenceModel(copy.deepcopy(native), ReferenceConfig())
        ref_rng = torch.get_rng_state().clone()
        torch.set_rng_state(state)
        actual = model.TrainingModel(copy.deepcopy(native), adapters.AdapterConfig())
        self.assertTrue(torch.equal(ref_rng, torch.get_rng_state()))
        self.assertEqual(model.primary_digest(actual), model.primary_digest(ref))
        for value in actual.audio_lm.text_model.model.model.attention_gate_logits.values():
            self.assertTrue(torch.equal(value, torch.full_like(value, -2.)))
            torch.testing.assert_close(value.sigmoid(), torch.full_like(value, .119202922), rtol=1e-6, atol=0.)


    def test_closed_gate_equals_native_singlepass_open_gate_participates_eager_sdpa(self):
        from transformers import LlamaForCausalLM
        for backend in ('eager', 'sdpa'):
            wrapped, _, _ = tiny_bundle(self.tokens, attention=backend); wrapped.eval()
            lm = wrapped.audio_lm.text_model.model; d = lm.model
            plain = LlamaForCausalLM(copy.deepcopy(lm.config)).eval()
            plain.load_state_dict({n.replace('.base.', '.'): v for n, v in lm.state_dict().items()
                                  if '.banks.' not in n and 'attention_gate_logits.' not in n}, strict=True)
            x, mask, p = self.inputs(d)
            with torch.no_grad():
                opened = d(inputs_embeds=x, attention_mask=mask, prefix_length=p).last_hidden_state
                for value in d.attention_gate_logits.values(): value.fill_(-1000.)
                got = d(inputs_embeds=x, attention_mask=mask, prefix_length=p).last_hidden_state
                want = plain.model(inputs_embeds=x*mask[:, :, None], attention_mask=recurrent.causal_mask(mask, 0, 10, x.dtype),
                    position_ids=(mask.cumsum(-1)-1).clamp_min(0), use_cache=False).last_hidden_state
            torch.testing.assert_close(got[mask.bool()], want[mask.bool()], rtol=2e-5, atol=2e-6)
            torch.testing.assert_close(opened[:, :p], got[:, :p], rtol=0., atol=0.)
            self.assertGreater(float((opened[:, p:]-got[:, p:]).abs().max()), 1e-5)
            self.assertEqual(d.last_layer_trace, tuple(range(32)))


    def test_independent_literal_attention_lora_forward_and_all_gradients(self):
        for backend in ('eager', 'sdpa'):
            wrapped, _, _ = tiny_bundle(self.tokens, attention=backend); wrapped.eval(); self.perturb(wrapped)
            d = wrapped.audio_lm.text_model.model.model; other = copy.deepcopy(d)
            x, mask, p = self.inputs(d); xr = x.detach().clone().requires_grad_(True)
            got = d(inputs_embeds=x, attention_mask=mask, prefix_length=p).last_hidden_state
            want = literal_reference(other, xr, mask)
            torch.testing.assert_close(got, want, rtol=3e-5, atol=3e-6)
            weights = torch.sin(torch.arange(got.numel())).reshape_as(got)
            (got*weights).sum().backward(); (want*weights).sum().backward()
            torch.testing.assert_close(x.grad, xr.grad, rtol=3e-4, atol=1e-5)
            reference = dict(other.named_parameters())
            for name, param in d.named_parameters():
                if param.requires_grad:
                    self.assertIsNotNone(param.grad, name)
                    torch.testing.assert_close(param.grad, reference[name].grad, rtol=3e-3, atol=2e-5, msg=name)

    def test_first_B_and_projector_gradients_then_A_learns_frozen_exact(self):
        wrapped, batch = self.batch(); d = wrapped.audio_lm.text_model.model.model
        frozen = model.frozen_digest(wrapped)
        opt = preflight.build_optimizer(wrapped, contract.geometry(272824))
        for step in range(2):
            opt.zero_grad(set_to_none=True); wrapped(batch).backward(); model.gradient_audit(wrapped, detailed=True)
            for n, p in wrapped.named_parameters():
                if n.startswith('audio_lm.projector.') or n.endswith('.lora_b') or '.attention_gate_logits.' in n:
                    self.assertGreater(float(p.grad.abs().sum()), 0., n)
                if n.endswith('.lora_a'):
                    if step == 0: self.assertEqual(float(p.grad.abs().sum()), 0., n)
                    else: self.assertGreater(float(p.grad.abs().sum()), 0., n)
            opt.step()
        self.assertEqual(model.frozen_digest(wrapped), frozen)

    def test_49_attention_32_ffn_original_positions_cache_lengths_and_diagnostics(self):
        wrapped, _, _ = tiny_bundle(self.tokens); wrapped.eval(); self.perturb(wrapped)
        d = wrapped.audio_lm.text_model.model.model; d.collect_diagnostics = True
        x, mask, p = self.inputs(d); calls, ffn_calls, norm_calls, input_norm_calls = [], [], [], []
        expected_positions = (mask.cumsum(-1)-1).clamp_min(0)
        def watch(m, a, kw, i):
            bank = m.q_proj.active_bank; calls.append((i, bank))
            start = p if bank == 'attn_t2' else 0
            states = a[0] if a else kw['hidden_states']
            self.assertEqual(states.shape[1], 10-start)
            self.assertTrue(torch.equal(kw['position_ids'], expected_positions[:, start:]))
            self.assertTrue(torch.equal(kw['cache_position'], torch.arange(start, 10)))
            self.assertEqual(kw['attention_mask'].shape, (2,1,10-start,10))
            if i in contract.LOOP_LAYERS:
                self.assertIsNotNone(kw['past_key_value'])
                self.assertEqual(kw['past_key_value'].calls, 0)
                self.assertEqual(kw['use_cache'], True)
            else:
                self.assertIsNone(kw['past_key_value'])
        handles = []
        for i, layer in enumerate(d.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(lambda m,a,kw,i=i: watch(m,a,kw,i), with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(lambda m,a,out,i=i: ffn_calls.append(i)))
            handles.append(layer.input_layernorm.register_forward_hook(lambda m,a,out,i=i: input_norm_calls.append(i)))
        handles.append(d.norm.register_forward_hook(lambda *_: norm_calls.append(1)))
        try:
            with torch.no_grad(): output = d(inputs_embeds=x, attention_mask=mask, prefix_length=p)
        finally:
            for handle in handles: handle.remove()
        self.assertEqual(calls, list(contract.ATTENTION_SCHEDULE))
        self.assertEqual(ffn_calls, list(range(32))); self.assertEqual(norm_calls, [1])
        self.assertEqual(len(input_norm_calls), 49)
        self.assertEqual(d.last_cache_audit, tuple((i,t,p,10) for i in contract.LOOP_LAYERS for t in (1,2)))
        self.assertIsNone(output.past_key_values)
        self.assertEqual(d.last_diagnostics['attention_calls'], 49)
        self.assertEqual(d.last_diagnostics['valid_suffix_tokens'], 7)
        self.assertEqual(set(d.last_diagnostics['layers_one_based']), {str(i+1) for i in contract.LOOP_LAYERS})
        self.assertAlmostEqual(d.last_diagnostics['final_suffix_rms'],
            float(output.last_hidden_state[:, p:][mask[:, p:].bool()].square().mean().sqrt()), places=6)
        json.dumps(d.last_diagnostics)


    def test_invalid_mask_positions_cache_recompute_and_reinstallation_rejected(self):
        wrapped, _, _ = tiny_bundle(self.tokens); d = wrapped.audio_lm.text_model.model.model
        x, mask, p = self.inputs(d)
        for extras in (dict(position_ids=torch.arange(10)[None].expand(2,-1)), dict(use_cache=True),
                       dict(past_key_values=object()), dict(prefix_length=0), dict(num_passes=3)):
            args = dict(inputs_embeds=x, attention_mask=mask, prefix_length=p); args.update(extras)
            with self.assertRaises(ValueError): d(**args)
        bad = mask.clone(); bad[0, 3] = 0
        with self.assertRaises(ValueError): d(inputs_embeds=x, attention_mask=bad, prefix_length=p)
        d.gradient_checkpointing = True
        with self.assertRaises(ValueError): d(inputs_embeds=x, attention_mask=mask, prefix_length=p)
        d.gradient_checkpointing = False
        with self.assertRaises(ValueError): recurrent.install(wrapped.audio_lm.text_model.model)
        wrapped.audit()

    def test_trained_effective_weight_merge_matches_native32(self):
        from transformers import LlamaForCausalLM
        wrapped, _, _ = tiny_bundle(self.tokens); wrapped.eval(); self.perturb(wrapped)
        lm = wrapped.audio_lm.text_model.model; d = lm.model
        with torch.no_grad():
            for gate in d.attention_gate_logits.values(): gate.fill_(-1000.)
        plain = LlamaForCausalLM(copy.deepcopy(lm.config)).eval()
        state = {n.replace('.base.', '.'): v.clone() for n,v in lm.state_dict().items() if '.banks.' not in n and 'attention_gate_logits.' not in n}
        with torch.no_grad():
            for name, module in lm.named_modules():
                if isinstance(module, adapters.MultiLoRALinear):
                    bank = module.banks['primary']
                    state[name+'.weight'] += (bank.lora_b @ bank.lora_a)*bank.scale
            plain.load_state_dict(state, strict=True)
            x, mask, p = self.inputs(d)
            got = d(inputs_embeds=x, attention_mask=mask, prefix_length=p).last_hidden_state
            want = plain.model(inputs_embeds=x*mask[:, :, None], attention_mask=recurrent.causal_mask(mask,0,10,x.dtype),
                position_ids=(mask.cumsum(-1)-1).clamp_min(0), use_cache=False).last_hidden_state
        torch.testing.assert_close(got[mask.bool()], want[mask.bool()], rtol=3e-5, atol=3e-6)

    def test_real960_gqa_repeated_attention_projector_backward(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
        from samsone.models.projectors import NonLinearProjector
        cfg = LlamaConfig(hidden_size=960, intermediate_size=2560, num_hidden_layers=32,
            num_attention_heads=15, num_key_value_heads=5, rope_theta=100000., attention_dropout=0.)
        cfg._attn_implementation = 'sdpa'
        layer = LlamaDecoderLayer(cfg, 9).requires_grad_(False)
        for parent, name in adapters.LORA_TARGETS:
            owner = getattr(layer, parent)
            module = adapters.MultiLoRALinear(getattr(owner, name), adapters.AdapterConfig())
            if parent == 'self_attn': module.add_second_attention(adapters.AdapterConfig())
            setattr(owner, name, module)
        projector = NonLinearProjector(384, 960)
        x = projector(torch.randn(1,50,384), torch.ones(1,50))[0][:,:6]
        positions = torch.arange(6)[None]; valid = torch.ones(1,6,dtype=torch.bool)
        rope = LlamaRotaryEmbedding(cfg)(x, positions)
        gate = torch.nn.Parameter(torch.full((1,1,960), -2.))
        output, parts = recurrent.repeated_attention_block(layer, x, gate, 3, valid,
            recurrent.causal_mask(valid,0,6,x.dtype), recurrent.causal_mask(valid,3,3,x.dtype), positions, rope)
        output.square().mean().backward()
        for param in projector.parameters(): self.assertGreater(float(param.grad.abs().sum()), 0.)
        self.assertGreater(float(gate.grad.abs().sum()), 0.)
        for module in layer.modules():
            if isinstance(module, adapters.MultiLoRALinear):
                self.assertIsNone(module.base.weight.grad)
                for bank in module.banks.values():
                    self.assertGreater(float(bank.lora_b.grad.abs().sum()), 0.)
        self.assertEqual(parts['first_cache'].output_length, 6)
        self.assertEqual(parts['second_cache'].output_length, 6)


    def test_data_exact_native_split_answer_eos_and_no_decode_index(self):
        f = training_fixture(self.folder/'data', 2)
        with patch('samsone_stage1.audio.load_audio', side_effect=AssertionError('no audit decoding')):
            index = data.build_index(f.output, self.tokens, self.folder/'cache')
        records = data.Records(index)
        self.addCleanup(records.close)
        codec = data.text_dataset(data.native_tokenizer(self.tokens))
        for i in range(len(records)):
            r = records[i]
            self.assertEqual(r['question']+r['suffix'], r['post'])
            self.assertEqual(r['response'][-1], 1)
            self.assertEqual(r['post'][-1], 0)
            self.assertEqual(r['post'].count(0), 1)
            self.assertTrue(r['answer_start_in_suffix'] > 0)
        bad = copy.deepcopy(f.rows[0]); bad['question'] = 'wrong question'
        with self.assertRaises(ValueError):
            data.encode_record(bad, codec)
        self.assertEqual(index, data.build_index(f.output, self.tokens, self.folder/'cache'))


    def test_split_padding_batch_vs_single_and_labels_positions(self):
        wrapped, batch = self.batch()
        wrapped.eval(); self.perturb(wrapped)
        args = wrapped.prepare_inputs(batch); labels = args.pop('labels')
        d = wrapped.audio_lm.text_model.model.model
        with torch.no_grad():
            full = d(**args).last_hidden_state
            for i in range(2):
                valid = args['attention_mask'][i].bool()
                q = int(batch['question_lengths'][i]); s = int(batch['suffix_lengths'][i])
                p = 52+q
                single = d(inputs_embeds=args['inputs_embeds'][i:i+1, valid],
                    attention_mask=torch.ones(1, p+s, dtype=torch.long), prefix_length=p).last_hidden_state
                torch.testing.assert_close(full[i, valid], single[0], rtol=3e-5, atol=3e-6)
                target = batch['suffix_ids'][i, batch['suffix_response'][i].bool()]
                self.assertTrue(torch.equal(labels[i, labels[i] != -100], target))
                self.assertEqual(int(target[-1]), 0)
                self.assertEqual(args['position_ids'][i, valid].tolist(), list(range(p+s)))
                self.assertEqual(int(labels[i, :args['prefix_length']].ne(-100).sum()), 0)


    def test_causality_no_future_gold_leak_with_open_gate(self):
        wrapped, _, _ = tiny_bundle(self.tokens); wrapped.eval(); self.perturb(wrapped)
        d = wrapped.audio_lm.text_model.model.model
        x, mask, p = self.inputs(d)
        with torch.no_grad():
            y = d(inputs_embeds=x, attention_mask=mask, prefix_length=p).last_hidden_state
            changed = x.clone(); changed[:, 7:] = torch.randn_like(changed[:, 7:])*10
            z = d(inputs_embeds=changed, attention_mask=mask, prefix_length=p).last_hidden_state
        torch.testing.assert_close(y[:, :7], z[:, :7], rtol=0, atol=0)


    def test_lr_endpoints_full_schedule_exact_tail_coverage(self):
        g = contract.geometry(272824)
        self.assertEqual((g['total_steps'], g['warmup_steps'], g['last_update_rows']), (8526, 427, 56))
        self.assertEqual(g['checkpoint_steps'], [2132, 4263, 6395, 8526])
        self.assertEqual([contract.lr_at(i, g) for i in (0, 426, 8525)], [1e-6, 1e-4, 1e-5])
        self.assertEqual(contract.lr_at(0, g, 'projector'), 2e-5)
        self.assertEqual(contract.lr_at(8525, g, 'projector'), 2e-6)
        for i in range(8526):
            from samsone356m_s2_l18_28x3_delta_reentry_sigmoid0.contract import lr_at as reference_lr
            self.assertEqual(contract.lr_at(i, g, 'other'), reference_lr(i, g, 'other'))
            self.assertEqual(contract.lr_at(i, g, 'projector'), reference_lr(i, g, 'projector'))
            self.assertEqual(contract.lr_at(i, g, 'projector'), contract.lr_at(i, g, 'projector_no_decay'))
            self.assertEqual(contract.lr_at(i, g, 'other'), contract.lr_at(i, g, 'no_decay'))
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
        for edit in ({'schema_version': 7}, {'schema_version': 6}, {'route': 'samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1'},
                     {'adapter_config': {}}, {'adapter_config': {**saved['adapter_config'], 'reentry_init': 'zero'}}, {'cursor': [3, 0]}):
            with self.assertRaises(ValueError): checkpoint.validate({**saved, **edit}, wrapped, opt, c)
        for kind in ('frozen', 'bank', 'second_bank', 'gate_shape', 'lr', 'moments', 'gate', 'old_exit'):
            bad = copy.deepcopy(saved)
            if kind == 'frozen':
                n = next(n for n in bad['state_dict'] if n.endswith('.base.weight')); bad['state_dict'][n].add_(1)
            elif kind == 'bank':
                n = next(n for n in bad['state_dict'] if '.primary.lora_b' in n); del bad['state_dict'][n]
            elif kind == 'second_bank':
                n = next(n for n in bad['state_dict'] if '.attn_t2.lora_b' in n); del bad['state_dict'][n]
            elif kind == 'gate_shape':
                n = next(n for n in bad['state_dict'] if '.attention_gate_logits.' in n)
                bad['state_dict'][n] = torch.zeros(1)
            elif kind == 'lr': bad['optimizer']['param_groups'][0]['lr'] *= 2
            elif kind == 'moments': next(iter(bad['optimizer']['state'].values()))['exp_avg'].fill_(float('nan'))
            elif kind == 'gate':
                bad['state_dict']['audio_lm.text_model.model.model.adapters.beta_logits'] = torch.zeros(2, 1, 1, 16)
            else:
                bad['state_dict']['audio_lm.text_model.model.model.adapters.exit_alpha'] = torch.zeros(1, 1, 16)
            with self.assertRaises(ValueError): checkpoint.validate(bad, wrapped, opt, c)


    def test_split_padded_width_above500_preserves_real_sequences(self):
        wrapped, batch = self.batch(); wrapped.eval()
        batch['question_ids'] = torch.full((2, 430), 3, dtype=torch.long)
        batch['question_lengths'] = torch.tensor([430, 5])
        batch['suffix_ids'] = torch.full((2, 440), 6, dtype=torch.long)
        batch['suffix_lengths'] = torch.tensor([10, 440])
        batch['suffix_response'] = torch.zeros(2, 440, dtype=torch.long)
        for i, length in enumerate((10, 440)):
            batch['suffix_ids'][i, length-1:] = 0
            batch['suffix_response'][i, length-2:length] = 1
        args = wrapped.prepare_inputs(batch)
        self.assertEqual(args['inputs_embeds'].shape[1], 922)
        self.assertEqual(args['prefix_length'], 482)
        self.assertEqual(args['attention_mask'].sum(-1).tolist(), [492, 497])
        self.assertEqual(args['labels'].ne(-100).sum(-1).tolist(), [2, 2])
        batch['question_lengths'][1] = 9
        with self.assertRaisesRegex(ValueError, 'real sequence exceeds'):
            wrapped.prepare_inputs(batch)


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
                    command = [sys.executable, "-u", "-B", str(ROOT / "tests/samsone356m_layer_attn2_cpu_worker.py"), str(path)]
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
            for expected_rng, actual_rng in zip(expected["random_state_by_rank"], actual["random_state_by_rank"]):
                self.assertEqual(expected_rng["python"], actual_rng["python"])
                self.assertEqual(expected_rng["numpy"][0], actual_rng["numpy"][0])
                self.assertTrue(torch.equal(expected_rng["numpy"][1], actual_rng["numpy"][1]))
                self.assertEqual(expected_rng["numpy"][2:], actual_rng["numpy"][2:])
                self.assertTrue(torch.equal(expected_rng["torch"], actual_rng["torch"]))
            LAST_RESUME_COMPARISONS.append(stats)
            print(json.dumps(stats), flush=True)


    def test_real_bash_preview_single_submission_and_preflight_failure(self):
        bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else "bash"
        wrapper = ROOT / "code/RSmol/run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh"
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
        self.assertIn("samsone356m_s2_layer_attn2_suffix_kv_gate_m2.train", calls)
        self.assertIn("--cleanup", calls)
        self.assertIn("--token", calls)


    def test_prefix_cache_graph_readonly_fresh_and_only_prefix(self):
        wrapped, _, _ = tiny_bundle(self.tokens); wrapped.eval(); self.perturb(wrapped)
        d = wrapped.audio_lm.text_model.model.model
        x, mask, p = self.inputs(d); observed = []
        def observe(kind, value):
            if kind == 'attention_repeat': observed.append(value)
        first = d(inputs_embeds=x, attention_mask=mask, prefix_length=p, observer=observe).last_hidden_state
        self.assertEqual(len(observed), 17)
        for value in observed:
            pk, pv = value['prefix']
            self.assertEqual(pk.shape[-2], p)
            self.assertTrue(pk.requires_grad); self.assertIsNotNone(pk.grad_fn)
            self.assertTrue(pv.requires_grad); self.assertIsNotNone(pv.grad_fn)
            self.assertIsNot(value['first_cache'], value['second_cache'])
            self.assertIs(value['second_cache'].prefix, value['first_cache'].prefix)
            saved = pk.clone(), pv.clone()
            gradients = torch.autograd.grad(value['second_attention'].square().sum(), (pk,pv), retain_graph=True)
            self.assertTrue(all(float(g.abs().sum()) > 0 for g in gradients))
            self.assertTrue(torch.equal(pk,saved[0])); self.assertTrue(torch.equal(pv,saved[1]))
            with self.assertRaises(ValueError):
                value['second_cache'].update(pk,pv,value['layer'])
        repeated = []
        second = d(inputs_embeds=x, attention_mask=mask, prefix_length=p,
                   observer=lambda kind, v: repeated.append(v) if kind == 'attention_repeat' else None).last_hidden_state
        torch.testing.assert_close(first, second, rtol=0., atol=0.)
        self.assertFalse({id(v['first_cache']) for v in observed} & {id(v['first_cache']) for v in repeated})
        self.assertFalse({id(v['second_cache']) for v in observed} & {id(v['second_cache']) for v in repeated})

    def test_second_input_residual_and_gate_before_single_ffn(self):
        wrapped, _, _ = tiny_bundle(self.tokens); wrapped.eval(); self.perturb(wrapped)
        d = wrapped.audio_lm.text_model.model.model
        x, mask, p = self.inputs(d); observed, raw, ffn, outputs = [], {}, {}, {}
        def observe(kind, value):
            if kind == 'attention_repeat': observed.append(value)
            if kind == 'block': outputs[value[0]] = value[1]
        handles = []
        for i in contract.LOOP_LAYERS:
            layer = d.layers[i]
            handles.append(layer.self_attn.register_forward_hook(
                lambda m,a,kw,out,i=i: raw.__setitem__((i,m.q_proj.active_bank),out[0]), with_kwargs=True))
            handles.append(layer.mlp.register_forward_hook(lambda m,a,out,i=i: ffn.__setitem__(i,out)))
        try:
            d(inputs_embeds=x, attention_mask=mask, prefix_length=p, observer=observe)
        finally:
            for h in handles: h.remove()
        for v in observed:
            i = v['layer']
            expected_first = (v['first_input']+raw[i,'primary'])*mask[:,:,None]
            torch.testing.assert_close(v['first'], expected_first, rtol=0., atol=0.)
            torch.testing.assert_close(v['second_input'], expected_first[:,p:], rtol=0., atol=0.)
            want = (v['second_input']+v['gate']*raw[i,'attn_t2'])*mask[:,p:,None]
            torch.testing.assert_close(v['before_ffn'][:,p:], want, rtol=0., atol=0.)
            torch.testing.assert_close(v['before_ffn'][:,:p], v['first'][:,:p], rtol=0., atol=0.)
            torch.testing.assert_close(outputs[i], (v['before_ffn']+ffn[i])*mask[:,:,None], rtol=0., atol=0.)

    def test_bank_switch_restores_on_exception_and_recipe_json_roundtrip(self):
        wrapped, _, _ = tiny_bundle(self.tokens); d = wrapped.audio_lm.text_model.model.model
        attention = d.layers[9].self_attn
        with self.assertRaises(RuntimeError):
            with adapters.attention_bank(attention, 'attn_t2'):
                self.assertTrue(all(getattr(attention,n).active_bank == 'attn_t2' for _,n in adapters.LORA_TARGETS[:4]))
                raise RuntimeError('fixture')
        self.assertTrue(all(getattr(attention,n).active_bank == 'primary' for _,n in adapters.LORA_TARGETS[:4]))
        self.assertEqual(json.loads(json.dumps(contract.RECIPE)), contract.RECIPE)
        for i, layer in enumerate(d.layers):
            for _, n in adapters.LORA_TARGETS[4:]:
                self.assertEqual(set(getattr(layer.mlp,n).banks), {'primary'})


