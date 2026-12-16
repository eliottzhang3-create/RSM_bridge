"""Dependency-light behavior, export, resume and submission tests.

Large-coverage fixtures below use synthetic scores, not production inference.
"""
from pathlib import Path
import copy
import io
import json
import math
import shlex
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_loop_exit_analysis import collect, config, dataset, reports, scoring, storage, submit, worker


def record(benchmark='mmau', index=0, group='perception'):
    base = {'benchmark': benchmark, 'row_index': index, 'official_row_index': index,
        'id': str(index), 'key': f'{benchmark}:{index}', 'choices': ['one', 'two', 'three', 'four'],
        'choice_valid_mask': [True]*4, 'gold_index': index % 4, 'group': group,
        'question': 'synthetic question', 'answer': 'one'}
    base['metadata_input_sha256'] = storage.digest(base)
    return base


def enriched(base):
    row = {**base, 'prompt_token_ids': [17]*256, 'candidate_token_ids': [1, 2, 3, 4],
        'waveform_sha256': 'synthetic-wave-'+base['key'], 'prefix_sha256': 'synthetic-model-prefix'}
    comparison = {k: row[k] for k in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
    comparison['metadata_input_sha256'] = row['metadata_input_sha256']
    row['comparison_input_sha256'] = storage.digest(comparison)
    return row


def question(base, target, checked=False):
    row = enriched(base)
    values = {}
    for j, name in enumerate(config.TARGETS[target]['readouts']):
        logits = [float(i) + j*.1*(i % 2) for i in range(4)]
        value = scoring.selected(row, logits, 6., 1., 7)
        trace = list(range(30)) if name == 'base_full' else (
            list(config.SCHEDULE) if name.endswith('t2') else list(range(20)))
        values[name] = {**value, 'execution': {'physical_schedule': trace}}
    return {**row, 'schema': config.SCHEMA, 'target': target, 'readouts': values,
        'native_equivalence': {'status': 'PASS', 'compared_vocabulary_logits': 49152,
                               'synthetic_fixture': True} if checked else None}


class ScoringTests(unittest.TestCase):
    def test_two_nlls_mass_and_entropy(self):
        row = record()
        values = [1., 2., 3., 4.]
        value = scoring.selected(row, values, 7., 2., 9)
        self.assertAlmostEqual(sum(value['option_probabilities_choice']), 1.)
        self.assertAlmostEqual(value['nll_vocab']-value['nll_choice'], -value['log_letter_mass'])
        self.assertEqual(value['prediction_index'], 3)
        self.assertLess(value['letter_mass'], .1)
        self.assertGreaterEqual(value['normalized_choice_entropy'], 0.)
        self.assertLessEqual(value['normalized_choice_entropy'], 1.)

    def test_empty_slots_ties_and_unmapped_gold(self):
        row = {**record(), 'choice_valid_mask': [True, False, True, True], 'gold_index': None}
        value = scoring.selected(row, [3., None, 3., 1.], 7., 2.)
        self.assertEqual(value['prediction_index'], 0)
        self.assertTrue(value['tie'])
        self.assertIsNone(value['option_probabilities_choice'][1])
        self.assertFalse(value['correct'])
        self.assertIsNone(value['nll_choice'])
        self.assertIsNone(value['gold_margin'])

    def test_extreme_logits_keep_finite_nll(self):
        value = scoring.selected(record(), [-2000., 2000., 0., 1.], 2001., .1)
        self.assertTrue(math.isfinite(value['nll_choice']))
        self.assertEqual(value['nll_choice'], 4000.)
        self.assertEqual(value['option_probabilities_choice'][0], 0.)

    def test_bad_mass_and_blank_logit_rejected(self):
        with self.assertRaises(ValueError):
            scoring.selected(record(), [1., 2., 3., 4.], 2., 1.)
        with self.assertRaises(ValueError):
            scoring.selected({**record(), 'choice_valid_mask': [True, False, True, True]}, [1., 2., 3., 4.], 8., 1.)

    def test_pairs_correct_degraded_and_jsd(self):
        first = scoring.selected(record(), [2., 1., 0., 0.], 5., 1.)
        second = scoring.selected(record(), [1., 2., 0., 0.], 5., 1.)
        result = scoring.paired(first, second)
        self.assertEqual(result['transition'], 'degraded')
        self.assertEqual(result['delta_correct'], -1.)
        self.assertGreater(result['jsd'], 0.)
        self.assertEqual(scoring.paired(first, first)['jsd'], 0.)


class DatasetTests(unittest.TestCase):
    def raw(self):
        return {'id': 'test', 'question': 'Question?', 'choices': ['F. Scott Fitzgerald', 'same', 'SAME', ''],
                'answer': 'F. Scott Fitzgerald', 'category': 'Semantic Layer'}

    def test_original_prompt_slots_and_names_preserved(self):
        raw = self.raw()
        value = dataset.normalize('mmar', raw, 0, 0)
        self.assertEqual(value['choices'], raw['choices'])
        self.assertEqual(value['choice_valid_mask'], [True, True, True, False])
        self.assertIn('a) f. scott fitzgerald', value['prompt'])
        self.assertTrue(value['prompt'].endswith('d)'))
        self.assertEqual(value['gold_index'], 0)

    def test_mmar_ambiguous_and_missing_gold_stay_unmapped(self):
        for answer in ('same', 'American\nColombian'):
            value = dataset.normalize('mmar', {**self.raw(), 'answer': answer}, 0, 0)
            self.assertIsNone(value['gold_index'])

    def test_mmau_duplicate_policy_exact_then_first(self):
        raw = {**self.raw(), 'sub-category': 'Instrumentation', 'choices': ['same', 'SAME', 'third'], 'answer': 'SAME'}
        self.assertEqual(dataset.normalize('mmau', raw, 0, 0)['gold_index'], 1)
        self.assertEqual(dataset.normalize('mmau', {**raw, 'answer': 'Same'}, 0, 0)['gold_index'], 0)

    def test_official_mmau_row731_preserves_all_eight_original_slots(self):
        fixture = storage.read_json(ROOT/'tests/fixtures/mizar_ced_loop_exit_mmau_eight_options.json')
        raw = fixture['record']
        value = dataset.normalize('mmau', raw, 731, fixture['official_row_index'])
        self.assertEqual(value['choices'], raw['choices'])
        self.assertEqual(value['gold_index'], 3)
        self.assertEqual(value['choice_valid_mask'], [True]*8)
        self.assertEqual(value['group'], 'reasoning')
        self.assertEqual(value['original_record'], raw)
        self.assertIn('f) a political rallyport g) forest h) desert', value['prompt'])
        self.assertEqual(dataset.option_layout([value])['original_option_counts'], {'8': 1})
        item = scoring.selected(value, [0.]*8, 10., 3.)
        self.assertAlmostEqual(item['nll_choice'], math.log(8))
        self.assertAlmostEqual(item['normalized_choice_entropy'], 1.)
        self.assertEqual(item['prediction_index'], 0)
        self.assertEqual(len(item['option_probabilities_choice']), 8)

    def test_candidate_letters_follow_actual_slots_and_reject_invalid_tokens(self):
        tokenizer = SimpleNamespace(all_special_ids=[0], encode=lambda letter, **kw: [ord(letter)])
        labels, ids = dataset.candidate_tokens(tokenizer, 8)
        self.assertEqual(labels, list('abcdefgh'))
        self.assertEqual(ids, list(range(ord('a'), ord('h')+1)))
        self.assertEqual(len(dataset.candidate_tokens(tokenizer, 26)[0]), 26)
        for count in (0, 1, 27):
            with self.assertRaises(ValueError):
                dataset.candidate_tokens(tokenizer, count)
        for encoder in (lambda letter, **kw: [0], lambda letter, **kw: [1, 2], lambda letter, **kw: [1]):
            with self.assertRaises(ValueError):
                dataset.candidate_tokens(SimpleNamespace(all_special_ids=[0], encode=encoder), 8)

    def test_diagnostic_names_invalid_field_and_option_count(self):
        raw = {**self.raw(), 'choices': ['x']*27}
        with self.assertRaisesRegex(ValueError, "choice_count.*27"):
            dataset.normalize('mmau', raw, 731, 731)


class StorageTests(unittest.TestCase):
    def test_tail_backup_and_only_missing_question_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory/'questions.jsonl'
            for i in range(13):
                storage.append(path, question(record(index=i), 'base'))
            with path.open('ab') as stream:
                stream.write(b'{"interrupted":')
            rows = storage.journal(path, recover=True)
            self.assertEqual(len(rows), 13)
            self.assertEqual(len(list(directory.glob('*.partial-*'))), 1)
            expected = {'records': {'mmau': [record(index=i) for i in range(20)], 'mmar': []}}
            completed = reports.coverage(rows, 'base', expected)
            self.assertEqual([r['key'] for r in expected['records']['mmau'] if r['key'] not in completed],
                             [f'mmau:{i}' for i in range(13, 20)])

    def test_complete_corruption_and_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'questions.jsonl'
            storage.append(path, {'value': 1})
            path.write_text(path.read_text().replace('"value": 1', '"value": 2'), encoding='utf-8')
            with self.assertRaises(ValueError):
                storage.journal(path, recover=True)
        row = question(record(), 'base')
        with self.assertRaises(ValueError):
            reports.coverage([row, row], 'base', {'records': {'mmau': [record()], 'mmar': []}})

    def test_identity_rejects_different_or_unowned_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with storage.lock(root):
                storage.claim(root, {'checkpoint': 'a'})
                storage.claim(root, {'checkpoint': 'a'})
                with self.assertRaises(ValueError):
                    storage.claim(root, {'checkpoint': 'b'})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'unowned').touch()
            with self.assertRaises(FileExistsError):
                storage.claim(root, {})


class SubmissionTests(unittest.TestCase):
    def test_exact_targets_and_3090_single_gpu_resources(self):
        args = submit.parse_args(['all', '--output-root', '/path containing spaces'])
        self.assertEqual(len(config.TARGETS), 3)
        self.assertEqual(sum(len(s['readouts']) for s in config.TARGETS.values()), 6)
        for name in config.TARGETS:
            command = submit.command(args, name, 'test')
            for flag, value in (('-p', 'pdgpu-3090'), ('-g', '1'), ('-c', '8'), ('-m', '32G'), ('-n', '1')):
                self.assertEqual(command[command.index(flag)+1], value)
            self.assertLessEqual(len(command[command.index('-j')+1]), 60)
            split = shlex.split(command[-1])
            self.assertEqual(split[split.index('--output-root')+1], str(args.output_root))
            self.assertTrue(str(config.binding(name)['checkpoint']).endswith('model--step-17313.ckpt'))

    def test_dry_run_has_no_assets_writes_or_submission(self):
        with patch.object(worker, 'preflight', side_effect=AssertionError('must not read assets')), \
                patch.object(submit.subprocess, 'run', side_effect=AssertionError('must not submit')), \
                redirect_stdout(io.StringIO()) as stream:
            self.assertEqual(submit.main(['all', '--check-args']), 0)
        lines = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([x['target'] for x in lines], list(config.TARGETS))

    def test_batch_submission_reports_failure_and_continues(self):
        fake = [SimpleNamespace(returncode=c, stdout='synthetic vc output', stderr='') for c in (0, 1, 0)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, 'ROOT', Path(tmp)), \
                patch.object(worker, 'preflight'), patch.object(submit.subprocess, 'run', side_effect=fake) as call, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(submit.main(['all']), 1)
            self.assertEqual(call.call_count, 3)
            report = storage.read_json(next((Path(tmp)/'log').glob('*.submission.json')))
            self.assertEqual([r['status'] for r in report['jobs']], ['SUBMITTED', 'FAILED', 'SUBMITTED'])


class ExportTests(unittest.TestCase):
    def make_fixture(self, root):
        manifest = {'records': {}}
        for benchmark in ('mmau', 'mmar'):
            rows = []
            for group, count in config.GROUPS[benchmark].items():
                start = len(rows)
                rows.extend(record(benchmark, start+i, group) for i in range(count))
            manifest['records'][benchmark] = rows
        manifest['dataset_sha256'] = storage.digest(manifest['records'])
        for target in config.TARGETS:
            directory = root/target
            directory.mkdir()
            identity = {'schema': config.SCHEMA, 'target': target, 'protocol': config.PROTOCOL,
                'dataset_sha256': manifest['dataset_sha256'], 'sources': {'analysis.py': 'synthetic'},
                'checkpoint': {'sha256': 'synthetic-'+target}}
            storage.write_json(directory/'run_config.json', identity)
            storage.write_json(directory/'input_manifest.json', manifest)
            storage.write_json(directory/'analysis_report.json', {'status': 'PASS', 'fixture': True})
            rows = []
            for benchmark in ('mmau', 'mmar'):
                for base in manifest['records'][benchmark]:
                    row = question(base, target, checked=base['row_index'] < 3 or base['row_index'] == 999)
                    storage.append(directory/'questions.jsonl', row)
                    rows.append(row)
            reports.write_target(directory, rows, target, bootstrap=False)

    def test_synthetic_2000_questions_six_exits_export_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.make_fixture(root)
            rows = collect.collect(root, bootstrap=False, archive=True)
            self.assertEqual(len(rows), 2000)
            self.assertEqual(sum(len(r['readouts']) for r in rows), 12000)
            self.assertTrue((root/'mizar_ced_loop_exit_results.tar.gz').is_file())
            summary = storage.read_json(root/'combined/summary.json')
            self.assertEqual(summary['readout_decisions'], 12000)
            self.assertEqual(len([r for r in summary['summary'] if r['cohort'] == 'mmar']), 6)
            # A validly re-checksummed input change must still block comparison.
            path = root/'mesh/questions.jsonl'
            raw = storage.journal(path)
            row = {k: v for k, v in raw[0].items() if k != 'record_sha256'}
            row['prompt_token_ids'][0] = 3
            inputs = {k: row[k] for k in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
            inputs['metadata_input_sha256'] = row['metadata_input_sha256']
            row['comparison_input_sha256'] = storage.digest(inputs)
            lines = path.read_text(encoding='utf-8').splitlines()
            lines[0] = json.dumps(storage.sealed(row))
            path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'tokenization or fixed20'):
                collect.collect(root, bootstrap=False, archive=False)

    def test_paired_bootstrap_handles_unmapped_nll(self):
        rows = []
        for i in range(8):
            base = record(index=i)
            if i == 0:
                base['gold_index'] = None
            rows.append(question(base, 'recursive'))
        result = reports.paired_summary(rows, config.PAIRS['recursive'], bootstrap=True)[0]
        self.assertEqual(result['delta_correct_n'], 8)
        self.assertEqual(result['delta_nll_choice_n'], 7)
        self.assertLessEqual(result['delta_correct_ci95_low'], result['delta_correct_ci95_high'])


if __name__ == '__main__':
    unittest.main()
