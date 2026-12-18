"""Native slot diagnostics with real small Llama CPU tensors and explicit fixtures."""
import importlib
from pathlib import Path
import io
import json
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_native_slots_analysis import artifacts, config, diagnostics, observer, regions, worker, submit, analysis
from mizar_ced_loop_exit_analysis import config as parent_config, scoring, storage


def base_record():
    return {'key': 'mmau:fixture', 'benchmark': 'mmau', 'row_index': 0, 'official_row_index': 0,
        'id': 'fixture', 'question': 'Which a) is right?', 'choices': ['one', '', 'F. Scott'],
        'prompt': 'which a) is right? a) one b)  c) f. scott', 'gold_index': 0,
        'choice_valid_mask': [True, False, True], 'candidate_token_ids': [2, 3, 4],
        'metadata_input_sha256': 'fixture-metadata', 'comparison_input_sha256': 'fixture-input',
        'prompt_original_token_count': 15, 'prompt_truncated': False}


def small_model(family, attention='eager'):
    import torch
    from transformers import LlamaConfig
    torch.manual_seed(1234)
    settings = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=30, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=1024, pad_token_id=17, eos_token_id=0, use_cache=False, attention_dropout=0.)
    settings._attn_implementation = attention
    settings.recursive_layer_count, settings.recursive_loops = 20, 2
    settings.logical_to_physical = list(parent_config.SCHEDULE)
    module = importlib.import_module('recursive_model_5_10x2_5_mesh' if family == 'mesh' else 'recursive_model_5_10_5')
    return module.RecursiveLlamaForCausalLM(settings).float().eval().requires_grad_(False)


class NativeTensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(1)

    def test_native_hooks_preserve_logits_state_queries_and_trace_eager_sdpa(self):
        torch = self.torch
        for family in config.TARGETS:
            for attention in ('eager', 'sdpa'):
                with self.subTest(family=family, attention=attention), torch.inference_mode():
                    lm = small_model(family, attention)
                    state = {k: v.clone() for k, v in lm.state_dict().items()}
                    prefix = torch.randn(1, 17, 16)
                    expected = lm(inputs_embeds=prefix, use_cache=False).logits
                    with observer.NativeObserver(lm, family) as seen:
                        actual = lm(inputs_embeds=prefix, use_cache=False).logits
                    seen.validate()
                    self.assertTrue(torch.equal(expected, actual))
                    self.assertEqual(seen.trace, list(parent_config.SCHEDULE))
                    self.assertEqual(len(seen.paired_cosine), 10)
                    for key, value in lm.state_dict().items():
                        self.assertTrue(torch.equal(value, state[key]), key)
                    if family == 'mesh':
                        memories, reads, errors = diagnostics.native_memory(seen)
                        self.assertEqual(errors, [0., 0., 0.])
                        self.assertTrue(torch.equal(reads[0], seen.tensors['H0']))
                        self.assertTrue(torch.equal(reads[1], seen.tensors['H1']))
                        self.assertTrue(torch.equal(reads[2], seen.tensors['final_read']))
                        self.assertFalse(torch.equal(memories[3][:, 0], prefix))

    def test_real383_five_slots_sources_lenses_independent_formula(self):
        import numpy as np
        torch = self.torch
        with torch.inference_mode():
            lm = small_model('mesh', 'sdpa')
            prefix = torch.randn(1, 383, 16)
            with observer.NativeObserver(lm, 'mesh') as seen:
                lm(inputs_embeds=prefix, use_cache=False)
            masks = np.zeros((len(config.REGIONS), 383), dtype=bool)
            masks[0, :126], masks[1, 126], masks[2, 127:180], masks[3, 180:382], masks[-1, 382] = True, True, True, True, True
            arrays, summary, lenses = diagnostics.observe(seen, base_record(), masks, full_trace=True)
            self.assertEqual(arrays['route_probabilities'].shape, (3, 2, 383, 5))
            self.assertEqual(arrays['full_sources'].shape, (4, 383, 16))
            self.assertEqual(arrays['memory_rms'].shape, (4, 383, 5))
            self.assertEqual(summary['native_reconstruction']['max_abs_error_by_phase'], [0., 0., 0.])
            np.testing.assert_allclose(arrays['route_probabilities'].sum(axis=-1), 1., atol=2e-7)
            self.assertTrue(np.isnan(arrays['memory_slot_cosine'][0, :, 1:, 1:]).all())
            source = arrays['decision_sources'].astype(np.float64)
            memory = np.zeros((5, 16))
            memory[0] = source[0]
            for phase in range(3):
                w, r = arrays['route_probabilities'][phase, :, -1].astype(np.float64)
                memory += w[:, None]*source[phase+1]
                np.testing.assert_allclose(memory, arrays['decision_memories'][phase+1], atol=2e-6, rtol=2e-6)
                coefficients = np.zeros(4)
                coefficients[0] = r[0]
                for written in range(phase+1):
                    coefficients[written+1] = np.dot(r, arrays['route_probabilities'][written, 0, -1])
                np.testing.assert_allclose(coefficients, arrays['read_source_coefficients'][phase, -1], atol=1e-12)
                native_read = (r[:, None]*memory).sum(axis=0)
                np.testing.assert_allclose(native_read, arrays['decision_reads'][phase], atol=2e-6)
                for slot in range(5):
                    direct = lm.lm_head(lm.model.norm(torch.tensor(memory[slot], dtype=torch.float32)))
                    actual = lenses[config.PHASES[phase]][f'slot{slot}']
                    expected = scoring.from_logits(base_record(), direct)
                    for key in ('prediction_index', 'correct'):
                        self.assertEqual(actual[key], expected[key])
                    self.assertAlmostEqual(actual['nll_choice'], expected['nll_choice'], places=5)
            self.assertEqual(set(lenses), set(config.PHASES))
            self.assertTrue(all(len(items) == 6 for items in lenses.values()))

    def test_hook_cleanup_on_exception_and_native_read_query_failure(self):
        torch = self.torch
        lm = small_model('mesh')
        try:
            with observer.NativeObserver(lm, 'mesh') as seen:
                raise RuntimeError('synthetic interruption')
        except RuntimeError:
            pass
        self.assertFalse(seen.handles)
        self.assertTrue(all(not layer._forward_hooks and not layer._forward_pre_hooks for layer in lm.model.layers))
        with torch.inference_mode(), observer.NativeObserver(lm, 'mesh') as seen:
            lm(inputs_embeds=torch.randn(1, 8, 16), use_cache=False)
        seen.queries[1, 'read'] = seen.queries[1, 'read']+1
        with self.assertRaisesRegex(ValueError, 'router query'):
            seen.validate()

    def test_silence_cache_encodes_zero_waveform_preserves_non_audio(self):
        torch = self.torch
        calls = []
        class Model:
            def generate_prefix_inference(self, inputs):
                calls.append(inputs)
                assert bool(inputs['audio1'].eq(0).all()) and bool(inputs['audio2'].eq(0).all())
                prefix = torch.cat((torch.full((1, 126, 16), .125), inputs['input']['embeddings']), dim=1)
                return prefix, None, None
        text = SimpleNamespace(tokenize=lambda prompt, length: {'embeddings': torch.ones(1, 257, 16)})
        runtime = (Model(), None, torch.device('cpu'), text)
        cache = worker.SilencePrefix(runtime)
        clean = torch.cat((torch.randn(1, 126, 16), torch.ones(1, 257, 16)), dim=1)
        silence, error = cache.build(clean, base_record(), validate=True)
        self.assertEqual(error, 0.)
        self.assertTrue(torch.equal(silence[:, 126:], clean[:, 126:]))
        self.assertTrue(bool(silence[:, :126].eq(.125).all()))
        cache.build(clean, base_record())
        self.assertEqual(len(calls), 2)

    def test_real_native_observation_to_both_condition_journal_and_arrays(self):
        import numpy as np
        torch = self.torch
        fixture = RegionAndStorageTests()
        record, tokenizer, ids, mask = fixture.fake_tokenizer()
        record.update(prompt_token_ids=ids, prompt_attention_mask_audit_only=mask,
                      waveform_sha256='fixture-clean-wave', prefix_sha256='fixture-prefix')
        binding = {key: record[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
        binding['metadata_input_sha256'] = record['metadata_input_sha256']
        record['comparison_input_sha256'] = storage.digest(binding)
        region_arrays, audit = regions.build(tokenizer, record, ids, mask)
        conditions, arrays = {}, dict(region_arrays)
        with torch.inference_mode():
            lm = small_model('mesh', 'sdpa')
            clean = torch.randn(1, 383, 16)
            silence = clean.clone()
            silence[:, :126] = 0.125
            payloads = {}
            for condition, prefix in (('clean', clean), ('silence', silence)):
                with observer.NativeObserver(lm, 'mesh') as seen:
                    full = lm(inputs_embeds=prefix, use_cache=False).logits[0, -1]
                payload, observation, lenses = diagnostics.observe(seen, record, region_arrays['region_masks'], full_trace=True)
                outputs, traces, anchor = worker.behavior(lm, prefix, 'mesh', full, True)
                input_audit = {key: record[key] for key in ('prompt_token_ids', 'candidate_token_ids',
                    'waveform_sha256', 'prefix_sha256', 'comparison_input_sha256')}
                if condition == 'silence':
                    input_audit['waveform_sha256'] = 'fixture-silence-wave'
                    value = {key: input_audit[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
                    value['metadata_input_sha256'] = record['metadata_input_sha256']
                    input_audit['comparison_input_sha256'] = storage.digest(value)
                conditions[condition] = {'input_audit': input_audit,
                    'readouts': {name: {**scoring.from_logits(record, vector), 'execution': traces[name]}
                                 for name, vector in outputs.items()},
                    'observation': observation, 'lenses': lenses, 'native_equivalence': anchor,
                    'execution': {'physical_schedule': seen.trace, 'use_cache': False}}
                arrays.update({condition+'/'+name: value for name, value in payload.items()})
                payloads[condition] = payload
            row = {**record, 'schema': config.SCHEMA, 'target': 'mesh', 'conditions': conditions,
                'regions': audit, 'full_source_trace': True,
                'clean_silence_observation': diagnostics.condition_differences(payloads['clean'], payloads['silence'],
                                                                            region_arrays['region_masks'])}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row['array_artifact'] = artifacts.write(root, row, arrays)
            worker.validate_row(row, 'mesh')
            storage.append(root/'questions.jsonl', row)
            saved = storage.journal(root/'questions.jsonl')
            artifacts.verify(root, saved[0], inspect=True)
            worker.validate_row(saved[0], 'mesh')
            wrong = {**saved[0], 'key': 'mmau:different'}
            with self.assertRaisesRegex(ValueError, 'different question'):
                artifacts.verify(root, wrong)
            with np.load(root/row['array_artifact']['relative_path']) as values:
                self.assertEqual(values['clean/route_probabilities'].shape, (3, 2, 383, 5))

    def test_source_projection_fractions_sum_to_one_with_cancellation(self):
        import numpy as np
        components = np.array([[[2., 0.], [-1., 1.], [.5, -.25]]])
        total = components.sum(axis=1)
        fractions = diagnostics.projection_fraction(components, total)
        self.assertAlmostEqual(float(fractions.sum()), 1.)
        self.assertLess(float(fractions[0, 1]), 0.)
        self.assertTrue(np.isnan(diagnostics.cosine(np.zeros(2), np.ones(2))))
        left = np.array([[1., 0., 0., 0., 0.]], dtype=np.float32)
        right = np.array([[0., 1., 0., 0., 0.]], dtype=np.float32)
        with np.errstate(all='raise'):
            self.assertAlmostEqual(float(diagnostics.js_divergence(left, right)[0]), np.log(2.))
            self.assertEqual(float(diagnostics.js_divergence(left, left)[0]), 0.)


class RegionAndStorageTests(unittest.TestCase):
    def fake_tokenizer(self):
        record = base_record()
        text, _ = regions.prompt_spans(record)
        spans = [(i, i+1) for i in range(len(text))]
        ids = [30+i % 20 for i in range(len(text))]+[0]
        spans += [(len(text)+1, len(text)+15)]
        mask = [1]*len(ids)
        spans += [(0, 0)]*(256-len(ids))
        mask += [0]*(256-len(ids))
        ids += [17]*(256-len(ids))
        tokenizer = SimpleNamespace(is_fast=True, eos_token_id=0,
            encode_plus=lambda **kw: {'input_ids': ids, 'attention_mask': mask, 'offset_mapping': spans})
        return record, tokenizer, ids, mask

    def test_regions_exact_prompt_question_fake_label_empty_slot_eos_pad_decision(self):
        import numpy as np
        record, tokenizer, ids, mask = self.fake_tokenizer()
        arrays, audit = regions.build(tokenizer, record, ids, mask)
        labels, slots = arrays['region_labels'], arrays['option_slot_indices']
        np.testing.assert_equal(arrays['region_masks'][:-1].sum(axis=0), 1)
        self.assertEqual(audit['decision_underlying_region'], 'padding')
        self.assertEqual(audit['counts']['audio'], 126)
        question_a = 127+record['prompt'].index('a)')
        self.assertEqual(config.REGIONS[labels[question_a]], 'question')
        self.assertEqual(slots[question_a], -1)
        self.assertIn(1, slots)
        self.assertEqual(audit['counts']['eos'], 1)

    def test_token_change_and_prompt_change_rejected(self):
        record, tokenizer, ids, mask = self.fake_tokenizer()
        with self.assertRaisesRegex(ValueError, 'changed native'):
            regions.build(tokenizer, record, [999]+ids[1:], mask)
        with self.assertRaisesRegex(ValueError, 'reconstruct'):
            regions.prompt_spans({**record, 'prompt': 'different'})

    def test_array_roundtrip_corrupt_resume_missing_and_no_pickle(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = base_record()
            item = artifacts.write(root, record, {'fixture': np.arange(12, dtype=np.float32).reshape(3, 4)})
            row = {**record, 'array_artifact': item}
            artifacts.verify(root, row, inspect=True)
            path = root/item['relative_path']
            with path.open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                artifacts.verify(root, row)
            with self.assertRaisesRegex(ValueError, 'object'):
                artifacts.write(root, record, {'bad': np.array([{}], dtype=object)})

    def test_selection_is100_deterministic_independent_of_gold_or_order(self):
        manifest = {'records': {b: [{'key': f'{b}:{i}', 'gold_index': i % 4} for i in range(1000)] for b in ('mmau', 'mmar')}}
        first = worker.trace_selection(manifest)
        for rows in manifest['records'].values():
            rows.reverse()
            for row in rows:
                row['gold_index'] = None
        self.assertEqual(first, worker.trace_selection(manifest))
        self.assertEqual(len(first), 100)
        self.assertEqual(sum(k.startswith('mmau:') for k in first), 50)

    def test_parent_sources_unchanged(self):
        self.assertGreater(len(artifacts.protected_sources()), 100)


class SubmissionTests(unittest.TestCase):
    def test_all_is_one_vc_job_single3090_and_quoted_output(self):
        args = worker.parser().parse_args(['--target', 'all', '--output-root', '/with spaces/results'])
        command = submit.command(args, 'tag')
        for flag, expected in (('-p', 'pdgpu-3090'), ('-g', '1'), ('-c', '8'), ('-m', '32G'), ('-n', '1')):
            self.assertEqual(command[command.index(flag)+1], expected)
        parsed = shlex.split(command[-1])
        self.assertEqual(parsed[parsed.index('--output-root')+1], str(args.output_root))
        self.assertEqual(parsed[parsed.index('--target')+1], 'all')
        self.assertLessEqual(len(command[command.index('-j')+1]), 60)

    def test_dry_run_no_preflight_or_submit_and_one_real_call_is_mocked(self):
        with patch.object(worker, 'preflight', side_effect=AssertionError('no assets')), \
                patch.object(submit.subprocess, 'run', side_effect=AssertionError('no vc')), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(submit.main(['--check-args']), 0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, 'ROOT', Path(tmp)), \
                patch.object(worker, 'preflight') as preflight, \
                patch.object(submit.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stdout='mock vc', stderr='')) as run, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(submit.main([]), 0)
            self.assertEqual(preflight.call_count, 2)
            self.assertEqual(run.call_count, 1)

    def test_all_workers_are_sequential_independent_processes_and_failure_propagates(self):
        order = []
        def run(argv, **kwargs):
            order.append(argv[argv.index('--target')+1])
            return SimpleNamespace(returncode=1 if len(order) == 1 else 0)
        with patch.object(worker.subprocess, 'run', side_effect=run):
            self.assertEqual(worker.main(['--target', 'all']), 1)
        self.assertEqual(order, ['mesh', 'recursive'])


if __name__ == '__main__':
    unittest.main()
