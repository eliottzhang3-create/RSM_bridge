"""Explicit synthetic full2000/8000-trajectory export; not model inference."""
from pathlib import Path
from collections import Counter
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_native_slots_analysis import config, analysis, artifacts, worker
from mizar_ced_loop_exit_analysis import config as parent_config, scoring, storage


def manifest_fixture():
    records = {}
    for benchmark in ('mmau', 'mmar'):
        rows = []
        for group, count in parent_config.GROUPS[benchmark].items():
            start = len(rows)
            for i in range(start, start+count):
                row = {'key': f'{benchmark}:{i}', 'id': str(i), 'benchmark': benchmark,
                    'row_index': i, 'official_row_index': i, 'group': group,
                    'choices': ['a', 'b', 'c', 'd'], 'choice_valid_mask': [True]*4,
                    'gold_index': i % 4 if benchmark != 'mmar' or i >= 5 else None,
                    'prompt': 'synthetic four option question', 'question': 'synthetic question'}
                row['metadata_input_sha256'] = storage.digest(row)
                rows.append(row)
        records[benchmark] = rows
    return {'records': records, 'dataset_sha256': storage.digest(records)}


class FullExportTests(unittest.TestCase):
    def create(self, root):
        import numpy as np
        manifest = manifest_fixture()
        trace_keys = worker.trace_selection(manifest)
        for target in config.TARGETS:
            directory = root/target
            directory.mkdir()
            storage.write_json(directory/'run_config.json', {'schema': config.SCHEMA, 'target': target,
                'protocol': config.PROTOCOL, 'dataset_sha256': manifest['dataset_sha256'],
                'sources': {'synthetic_common_source': 'fixture'}, 'trace_keys': trace_keys})
            storage.write_json(directory/'input_manifest.json', manifest)
            storage.write_json(directory/'analysis_report.json', {'status': 'PASS', 'synthetic_fixture': True})
            for records in manifest['records'].values():
                for base in records:
                    row = {**base, 'schema': config.SCHEMA, 'target': target,
                        'prompt_token_ids': [17]*256, 'candidate_token_ids': [2, 3, 4, 5],
                        'waveform_sha256': 'synthetic-clean-'+base['key'],
                        'full_source_trace': base['key'] in trace_keys, 'conditions': {}}
                    fingerprint = {key: row[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
                    fingerprint['metadata_input_sha256'] = base['metadata_input_sha256']
                    row['comparison_input_sha256'] = storage.digest(fingerprint)
                    arrays = {'region_masks': np.zeros((9, 383), dtype=bool)}
                    for condition in config.CONDITIONS:
                        inputs = {key: row[key] for key in ('prompt_token_ids', 'candidate_token_ids',
                            'waveform_sha256', 'comparison_input_sha256')}
                        if condition == 'silence':
                            inputs['waveform_sha256'] = 'synthetic-silence'
                            fingerprint['waveform_sha256'] = inputs['waveform_sha256']
                            inputs['comparison_input_sha256'] = storage.digest(fingerprint)
                        result = scoring.selected(row, [1., 2., 3., 4.], 7., 2., 12)
                        readouts = {}
                        for name in parent_config.TARGETS[target]['readouts']:
                            trace = list(parent_config.SCHEDULE) if name.endswith('t2') else list(range(20))
                            readouts[name] = {**result, 'execution': {'physical_schedule': trace}}
                        checked = base['row_index'] < 3 or base['row_index'] == 999
                        lenses = {phase: {name: {**result, 'input_rms': 1., 'zero_vector': False,
                            'gold_vocab_rank_competition': 3} for name in [*(f'slot{b}' for b in range(5)), 'native_read']}
                            for phase in config.PHASES} if target == 'mesh' else {}
                        row['conditions'][condition] = {'input_audit': inputs, 'readouts': readouts,
                            'observation': {'native_reconstruction': {'status': 'PASS'}}, 'lenses': lenses,
                            'execution': {'physical_schedule': list(parent_config.SCHEDULE)},
                            'native_equivalence': {'status': 'PASS', 'compared_vocabulary_logits': 49152,
                                                  'observer_vs_unobserved_max_abs': 0} if checked else None}
                        arrays[condition+'/decision_sources'] = np.zeros((4, 576), dtype=np.float32)
                        if target == 'mesh':
                            arrays[condition+'/route_probabilities'] = np.full((3, 2, 383, 5), .2, dtype=np.float32)
                        if row['full_source_trace']:
                            arrays[condition+'/full_sources'] = np.zeros((4, 383, 576), dtype=np.float32)
                    row['array_artifact'] = artifacts.write(directory, row, arrays)
                    worker.validate_row(row, target)
                    storage.append(directory/'questions.jsonl', row)
        return manifest

    def test_full_synthetic2000_collect_archive_and_incomplete_inputs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            self.create(root)
            analysis.collect(root, bootstrap=False, archive=True)
            summary = storage.read_json(root/'combined/summary.json')
            self.assertEqual(summary['native_trajectories'], 8000)
            self.assertEqual(summary['behavior_decisions'], 20000)
            self.assertTrue((root/'mizar_ced_native_slots_results.tar.gz').is_file())
            self.assertTrue((root/'mesh/decision_lenses.csv').is_file())
            data = storage.read_json(root/'recursive/analysis_report.json')
            storage.write_json(root/'recursive/analysis_report.json', {**data, 'status': 'FAILED'})
            with self.assertRaisesRegex(ValueError, 'complete PASS'):
                analysis.collect(root, bootstrap=False, archive=False)

    def test_gain_interaction_uses_paired_questions_and_bootstrap(self):
        rows = []
        for i in range(20):
            row = {'key': f'mmau:{i}', 'benchmark': 'mmau', 'group': 'perception', 'conditions': {}}
            for condition in config.CONDITIONS:
                row['conditions'][condition] = {'readouts': {
                    'recursive_t1': {'correct': i % 2 == 0},
                    'recursive_t2': {'correct': i % 2 == 0 or condition == 'clean'}}}
            rows.append(row)
        result = analysis.gains(rows, 'recursive', bootstrap=True)[0]
        self.assertEqual(result['clean_gain']['mean'], .5)
        self.assertEqual(result['silence_gain']['mean'], 0.)
        self.assertEqual(result['clean_minus_silence_gain']['mean'], .5)
        self.assertLessEqual(result['clean_minus_silence_gain']['ci95_low'], .5)


if __name__ == '__main__':
    unittest.main()
