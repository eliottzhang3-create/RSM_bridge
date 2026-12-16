"""Real small 30-layer/20-physical Llama models, synthetic CPU inputs, no assets."""
import importlib
import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_loop_exit_analysis import config, dataset, engine, scoring, worker, training_sources

HAS_TENSORS = all(importlib.util.find_spec(name) is not None for name in ('torch', 'transformers'))


@unittest.skipUnless(HAS_TENSORS, 'requires existing torch and transformers')
class TensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.set_num_threads(1)
        cls.torch, cls.Config, cls.Base = torch, LlamaConfig, LlamaForCausalLM

    def model(self, family, attention='eager'):
        torch = self.torch
        torch.manual_seed(1234)
        settings = self.Config(vocab_size=64, hidden_size=16, intermediate_size=32,
            num_hidden_layers=30, num_attention_heads=2, num_key_value_heads=1,
            max_position_embeddings=1024, pad_token_id=17, eos_token_id=0,
            use_cache=False, attention_dropout=0.)
        settings._attn_implementation = attention
        if family == 'base':
            model = self.Base(settings)
        else:
            settings.recursive_layer_count, settings.recursive_loops = 20, 2
            settings.logical_to_physical = list(config.SCHEDULE)
            module = importlib.import_module('recursive_model_5_10x2_5_mesh' if family == 'mesh' else 'recursive_model_5_10_5')
            model = module.RecursiveLlamaForCausalLM(settings)
        return model.float().eval().requires_grad_(False)

    def test_all_families_native_equivalence_eager_sdpa_and_state_unchanged(self):
        torch = self.torch
        for attention in ('eager', 'sdpa'):
            for family in config.TARGETS:
                with self.subTest(attention=attention, family=family), torch.inference_mode():
                    model = self.model(family, attention)
                    state = {k: v.clone() for k, v in model.state_dict().items()}
                    prefix = torch.randn(1, 9, 16)
                    before = model(inputs_embeds=prefix, attention_mask=None, use_cache=False).logits[0, -1]
                    outputs, traces = engine.readouts(model, prefix, family)
                    full = config.TARGETS[family]['readouts'][-1]
                    self.assertTrue(torch.equal(outputs[full], before))
                    self.assertEqual(engine.check_native(model, prefix, outputs[full], family)['max_abs_error'], 0.)
                    self.assertEqual(set(outputs), set(config.TARGETS[family]['readouts']))
                    for name, value in traces.items():
                        self.assertEqual(len(value['physical_schedule']), 30 if name == full else 20)
                    for key, value in model.state_dict().items():
                        self.assertTrue(torch.equal(value, state[key]), key)

    def test_mechanically_early_exits_do_not_depend_on_second_pass(self):
        torch = self.torch
        for family in ('recursive', 'mesh'):
            with self.subTest(family=family), torch.inference_mode():
                model = self.model(family)
                prefix = torch.randn(1, 11, 16)
                original, _ = engine.readouts(model, prefix, family)
                calls = [0]
                def change_second_pass(_module, _inputs, output):
                    calls[0] += 1
                    if calls[0] == 2:
                        return output + .7 if isinstance(output, torch.Tensor) else (output[0]+.7, *output[1:])
                hook = model.model.layers[5].register_forward_hook(change_second_pass)
                changed, _ = engine.readouts(model, prefix, family)
                hook.remove()
                for name in config.TARGETS[family]['readouts'][:-1]:
                    self.assertTrue(torch.equal(original[name], changed[name]))
                self.assertFalse(torch.equal(original[config.TARGETS[family]['readouts'][-1]], changed[config.TARGETS[family]['readouts'][-1]]))

    def test_mesh_queries_match_independent_native_snapshots(self):
        torch = self.torch
        module = importlib.import_module('recursive_model_5_10x2_5_mesh')
        model = self.model('mesh')
        core = model.model
        with torch.inference_mode():
            prefix = torch.randn(1, 13, 16)
            core.audit_mode = True
            model(inputs_embeds=prefix, use_cache=False)
            h0, h1 = [v.clone() for v in core.last_core_inputs]
            m1 = core.last_memory_write_history[1].clone()
            core.audit_mode = False
            position_ids = torch.arange(13).unsqueeze(0)
            mask = module._causal_mask(None, batch_size=1, query_length=13, past_length=0,
                dtype=prefix.dtype, device=prefix.device)
            rope = core.rotary_emb(prefix, position_ids=position_ids)
            expected = []
            for query in (h0, h1):
                hidden = core._read(m1, core.read_routers[2](query).float().softmax(-1))
                for layer in core.layers[15:20]:
                    hidden = module._call_layer(layer, hidden, attention_mask=mask, position_ids=position_ids,
                        cache=None, use_cache=False, cache_position=position_ids[0], position_embeddings=rope,
                        output_attentions=False)[0]
                expected.append(model.lm_head(core.norm(hidden))[0, -1])
            outputs, evidence = engine.readouts(model, prefix, 'mesh')
            self.assertTrue(torch.equal(outputs['mesh_t1_direct'], expected[0]))
            self.assertTrue(torch.equal(outputs['mesh_t1_bridge'], expected[1]))
            self.assertFalse(torch.equal(expected[0], expected[1]))
            self.assertEqual(evidence['mesh_t1_direct']['query'], 'H0_loop1_input')
            self.assertEqual(evidence['mesh_t1_bridge']['query'], 'H1_normal_read1')

    def test_mesh_second_write_and_cross_sample_isolation(self):
        torch = self.torch
        model = self.model('mesh')
        with torch.inference_mode():
            first, second = torch.randn(1, 12, 16), torch.randn(1, 12, 16)
            expected, _ = engine.readouts(model, first, 'mesh')
            engine.readouts(model, second, 'mesh')
            repeated, _ = engine.readouts(model, first, 'mesh')
            for name in expected:
                self.assertTrue(torch.equal(expected[name], repeated[name]))
            model.model.write_routers[2].bias.add_(torch.arange(5.)*2)
            changed, _ = engine.readouts(model, first, 'mesh')
            self.assertTrue(torch.equal(changed['mesh_t1_direct'], expected['mesh_t1_direct']))
            self.assertTrue(torch.equal(changed['mesh_t1_bridge'], expected['mesh_t1_bridge']))
            self.assertFalse(torch.equal(changed['mesh_t2'], expected['mesh_t2']))

    def test_real_prefix383_all_positions_and_last_position_scoring(self):
        torch = self.torch
        for family in ('recursive', 'mesh'):
            with self.subTest(family=family), torch.inference_mode():
                model = self.model(family, 'sdpa')
                outputs, evidence = engine.readouts(model, torch.randn(1, 383, 16), family)
                row = {'choices': ['a', '', 'c', 'd', 'e', 'f', 'g', 'h'],
                       'choice_valid_mask': [True, False, True, True, True, True, True, True],
                       'gold_index': 3, 'candidate_token_ids': list(range(2, 10))}
                for name, logits in outputs.items():
                    result = scoring.from_logits(row, logits)
                    self.assertAlmostEqual(result['nll_vocab']-result['nll_choice'], -result['log_letter_mass'])
                    self.assertIsNone(result['option_logits'][1])
                    self.assertEqual(len(result['option_logits']), 8)
                    self.assertEqual(evidence[name]['coda_positions'], 383)

    def test_baseline_loader_fp32_destinations_strict_and_ddp_prefix(self):
        """Real CPU tensor copy; CUDA discovery/transfer and assets are explicitly mocked."""
        torch = self.torch
        from transformers import AutoTokenizer
        dataset.reference()
        adapter = importlib.import_module('mizar_s1_ced_eval_runtime')
        calls = []

        class SmallModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.float16))
                self.caption_decoder = SimpleNamespace(lm=SimpleNamespace(get_input_embeddings=lambda:
                    SimpleNamespace(num_embeddings=49152)))

            def float(self):
                calls.append('float')
                return super().float()

            def load_state_dict(self, state_dict, strict=True):
                calls.append('strict_load')
                if not strict or self.weight.dtype != torch.float32:
                    raise AssertionError('FP32 strict destinations required')
                return super().load_state_dict(state_dict, strict=strict)

            def to(self, *_args, **_kwargs):
                calls.append('mock_cuda_transfer')
                return self

        tokenizer = SimpleNamespace(pad_token='!', add_special_tokens=lambda _x: 0, encode=lambda _x: [17])
        route = SimpleNamespace(validate_tokenizer_contract=lambda *args: {'fixture': True})
        modules = {'contract': route, 'models.mellow': SimpleNamespace(Mellow=lambda **kw: SmallModel()),
                   'data.audiotext_dataset': SimpleNamespace(AudioTextDataset=type('FakeText', (), {})),
                   'data.fixed20': SimpleNamespace()}
        saved_value = torch.tensor([1.1234567, -.8765432], dtype=torch.float32)
        contract = {'text_model_dir': 'mock-text', 'ced_model_dir': 'mock-ced', 'geometry': {}}
        original_read_json = worker.storage.read_json
        for ddp in (False, True):
            calls.clear()
            state = {('module.' if ddp else '')+'weight': saved_value}
            saved = {'state_dict': state, 'contract_sha256': 'synthetic-contract', 'route_variant': 'synthetic-route', 'total_step': 17313}
            with patch.object(adapter, 'import_training_route', return_value=modules), \
                    patch.object(adapter, 'validate_checkpoint', return_value=contract) as validate, \
                    patch.object(adapter, 'audit_assets', return_value={}), \
                    patch.object(worker.storage, 'read_json', side_effect=lambda path:
                        {} if Path(path).name == 'runtime.json' else original_read_json(path)), \
                    patch.object(torch, 'load', return_value=saved), \
                    patch.object(torch.cuda, 'is_available', return_value=True), \
                    patch.object(torch.cuda, 'set_device'), patch.object(torch.cuda, 'manual_seed_all'), \
                    patch.object(AutoTokenizer, 'from_pretrained', return_value=tokenizer):
                runtime = worker.load_runtime(config.binding('base'))
            self.assertEqual(calls, ['float', 'strict_load', 'mock_cuda_transfer'])
            self.assertTrue(torch.equal(runtime[0].weight, saved_value))
            self.assertTrue(runtime[5]['strict_state_dict'])
            self.assertEqual(runtime[5]['ddp_prefix_normalized'], ddp)
            self.assertEqual(validate.call_args.args[-2:], (17313, (8, 8, 4)))

    def test_historical_routes_import_with_verified_live_shared_decoders(self):
        """Import real route code; optional audio I/O modules are placeholders only."""
        import types
        modules = {name: types.ModuleType(name) for name in ('torchaudio', 'soundfile')}
        dataset.reference()
        training_sources.activate()
        with patch.dict(sys.modules, modules):
            for target in config.TARGETS:
                spec = config.binding(target)
                adapter = importlib.import_module(spec['adapter'])
                loaded = adapter.import_training_route(spec['route_root'])
                for name, module in loaded.items():
                    self.assertTrue(Path(module.__file__).resolve().is_relative_to(spec['route_root'].resolve()), name)
                self.assertEqual(loaded['contract'].code_digest(),
                                 training_sources.manifest()['targets'][target]['training_code_sha256'])
                self.assertTrue(hasattr(loaded['models.mellow'].Mellow, 'generate_prefix_inference'))
                if target != 'base':
                    text = importlib.import_module('models.recursive_text')
                    cls = text._import_recursive_model()[0]
                    name = 'recursive_model_5_10x2_5_mesh' if target == 'mesh' else 'recursive_model_5_10_5'
                    self.assertIs(cls, importlib.import_module(name).RecursiveLlamaForCausalLM)


if __name__ == '__main__':
    unittest.main()
