"""Exact recovery contracts; synthetic2000 replay is explicitly NOT inference."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from mizar_ced_native_slots_array_recovery import recover, submit
from mizar_ced_native_slots_analysis import artifacts, config, worker
from mizar_ced_loop_exit_analysis import config as parent, scoring, storage
import test_mizar_ced_native_slots_submit_stdlib as stdlib_tests


def fixture_row(benchmark, index, group):
    base = {'key': f'{benchmark}:fixture-{index}', 'id': f'fixture-{index}',
        'benchmark': benchmark, 'row_index': index, 'official_row_index': index,
        'group': group, 'question': 'synthetic', 'choices': ['one', 'two'],
        'choice_valid_mask': [True, True], 'gold_index': index % 2, 'prompt': 'synthetic two options'}
    base['metadata_input_sha256'] = storage.digest(base)
    row = {**base, 'schema': config.SCHEMA, 'target': 'mesh',
        'prompt_token_ids': [17]*256, 'candidate_token_ids': [2, 3],
        'waveform_sha256': 'explicit-synthetic-'+base['key']}
    binding = {key: row[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
    binding['metadata_input_sha256'] = base['metadata_input_sha256']
    row['comparison_input_sha256'] = storage.digest(binding)
    row['conditions'] = {}
    result = scoring.selected(row, [1., 2.], 5., 1., 12)
    for condition in config.CONDITIONS:
        inputs = {key: row[key] for key in ('prompt_token_ids', 'candidate_token_ids',
                                          'waveform_sha256', 'comparison_input_sha256')}
        row['conditions'][condition] = {'input_audit': inputs,
            'readouts': {name: {**result, 'execution': {'physical_schedule': list(parent.SCHEDULE)
                if name.endswith('t2') else list(range(20))}} for name in parent.TARGETS['mesh']['readouts']},
            'observation': {'native_reconstruction': {'status': 'PASS'}},
            'lenses': {phase: {name: dict(result) for name in [*(f'slot{i}' for i in range(5)), 'native_read']}
                       for phase in config.PHASES},
            'execution': {'physical_schedule': list(parent.SCHEDULE)}, 'native_equivalence': None}
    return base, row


def write_array(directory, row):
    import numpy as np
    # Small explicit storage fixture, not production-sized model hidden states.
    row['array_artifact'] = artifacts.write(directory, row,
        {'synthetic_not_model_vectors': np.arange(10, dtype=np.float32).reshape(2, 5)})


def complete_fixture(root):
    original = root/'mesh'
    original.mkdir()
    (root/'recursive').mkdir()
    storage.write_json(root/'recursive/keep.json', {'do_not_rerun_or_change': True})
    records, rows = {}, []
    for benchmark in ('mmau', 'mmar'):
        records[benchmark] = []
        for group, count in parent.GROUPS[benchmark].items():
            for _ in range(count):
                base, row = fixture_row(benchmark, len(records[benchmark]), group)
                records[benchmark].append(base)
                rows.append(row)
    manifest = {'records': records, 'files': [], 'dataset_sha256': storage.digest(records)}
    selected = worker.trace_selection(manifest)
    identity = {'schema': config.SCHEMA, 'target': 'mesh', 'protocol': config.PROTOCOL,
        'dataset_sha256': manifest['dataset_sha256'], 'input_files': [],
        'sources': {'EXPLICIT_SYNTHETIC': 'not-inference'}, 'trace_keys': selected}
    for row in rows:
        row['full_source_trace'] = row['key'] in selected
        write_array(original, row)
        storage.append(original/'questions.jsonl', row)
    storage.write_json(original/'run_config.json', identity)
    storage.write_json(original/'input_manifest.json', manifest)
    report = {'status': 'PASS', 'questions': 2000, 'synthetic_fixture': True,
              'parameter_buffer_sha256_before': 'synthetic-constant',
              'parameter_buffer_sha256_after': 'synthetic-constant'}
    storage.write_json(original/'analysis_report.json', report)
    (original/'behavior_summary.csv').write_text('synthetic,keep\n', encoding='utf-8')
    template = root/'fixture_template/mesh'
    shutil.copytree(original, template, ignore=shutil.ignore_patterns('arrays'))
    # Move the fixture arrays away: original results now model the user's loss.
    (original/'arrays').rename(template/'arrays')
    return identity, template, report


class RecoveryTests(unittest.TestCase):
    def test_complete2000_restoration_interruption_and_retry_preserve_original_files(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            identity, template, native_report = complete_fixture(root)
            before = recover.preserved_files(root)
            args = recover.parser().parse_args(['--output-root', str(root)])
            calls = []
            def replay(native_args):
                calls.append(native_args.target)
                destination = native_args.output_root/'mesh'
                self.assertNotEqual(destination, root/'mesh')
                shutil.copytree(template, destination)
                return native_report
            with patch.object(recover, 'preflight', return_value=identity), \
                    patch.object(worker, 'run', side_effect=replay), \
                    patch.object(recover, 'verify_arrays', side_effect=RuntimeError('interrupt after atomic rename')):
                first = recover.run(args)
            self.assertEqual(first['status'], 'FAILED')
            self.assertIn('interrupt after atomic rename', first['error'])
            self.assertEqual(calls, ['mesh'])
            self.assertTrue((root/'mesh/arrays').is_dir())
            self.assertEqual(recover.preserved_files(root), before)
            with patch.object(recover, 'preflight', return_value=identity), \
                    patch.object(worker, 'run', side_effect=AssertionError('already restored: no replay')):
                final = recover.run(args)
            self.assertEqual(final['status'], 'PASS')
            self.assertEqual(final['mode'], 'ALREADY_RESTORED_EXACT')
            self.assertEqual(final['restored_arrays'], 2000)
            self.assertFalse(final['recursive_rerun'])
            self.assertEqual(recover.preserved_files(root), before)

    def test_replay_scientific_change_and_bad_array_never_match_old_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, row = fixture_row('mmau', 0, 'perception')
            row['full_source_trace'] = True
            write_array(root, row)
            identity = {'explicit_fixture': True}
            storage.write_json(root/'run_config.json', identity)
            storage.write_json(root/'analysis_report.json', {'status': 'PASS', 'questions': 2000})
            storage.append(root/'questions.jsonl', row)
            recover.check_reproduction(identity, [row], root)
            changed = copy.deepcopy(row)
            changed['conditions']['clean']['observation']['added_scientific_change'] = True
            (root/'questions.jsonl').write_bytes(b'')
            storage.append(root/'questions.jsonl', changed)
            with self.assertRaisesRegex(ValueError, 'exact replay differs'):
                recover.check_reproduction(identity, [row], root)
            (root/'questions.jsonl').write_bytes(b'')
            storage.append(root/'questions.jsonl', row)
            path = root/row['array_artifact']['relative_path']
            path.write_bytes(path.read_bytes()+b'corrupted')
            with self.assertRaisesRegex(ValueError, 'corrupt/missing'):
                recover.check_reproduction(identity, [row], root)

    def test_only_resume_anchors_may_differ_without_changing_scientific_content(self):
        _base, row = fixture_row('mmau', 2, 'perception')
        other = copy.deepcopy(row)
        other['conditions']['clean']['native_equivalence'] = {'status': 'PASS',
            'observer_vs_unobserved_max_abs': 0, 'compared_vocabulary_logits': 49152}
        other['silence_prefix_equivalence_max_abs'] = 0
        self.assertEqual(recover.comparable(row), recover.comparable(other))
        other['conditions']['clean']['native_equivalence']['observer_vs_unobserved_max_abs'] = .1
        with self.assertRaisesRegex(ValueError, 'equivalence anchor'):
            recover.comparable(other)

    def test_unsafe_directories_and_existing_arrays_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for suffix in ('mesh', 'recursive', 'combined', '..'):
                args = recover.parser().parse_args(['--output-root', str(root),
                    '--recovery-root', str(root/suffix)])
                with self.assertRaisesRegex(ValueError, 'separate recovery directory'):
                    recover.locations(args)
            args = recover.parser().parse_args(['--output-root', str(root), '--target', 'recursive'])
            with self.assertRaisesRegex(ValueError, 'mesh only'):
                recover.locations(args)
            original, replay = root/'mesh', root/'stage/recomputed/mesh'
            (original/'arrays').mkdir(parents=True)
            (replay/'arrays').mkdir(parents=True)
            sentinel = original/'arrays/keep.txt'
            sentinel.write_text('keep', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'existing original arrays'):
                recover.publish_arrays(root, original, replay)
            self.assertEqual(sentinel.read_text(), 'keep')

    def test_original_source_identities_are_all_unchanged(self):
        import hashlib
        files = storage.read_json(recover.PACKAGE/'parent_sources.json')
        self.assertGreaterEqual(len(files), 131)
        for name, expected in files.items():
            self.assertEqual(hashlib.sha256((config.ROOT/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest(), expected)

    def test_both_new_bash_scripts_parse(self):
        for relative in ('code/RSmol/mizar_ced_native_slots_array_recovery/run.sh',
                         'code/RSmol/run_mizar_ced_native_slots_recover_mesh_arrays_3090.sh'):
            self.assertNotIn(b'\r\n', (ROOT/relative).read_bytes())
            result = subprocess.run(['bash', '-n', relative], cwd=ROOT,
                capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)


class RecoveryStdlibTests(unittest.TestCase):
    def test_recovery_help_check_and_real_preflight_single_gpu_submit_without_site_packages(self):
        script = '''
        import contextlib, io, json, tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch
        from mizar_ced_native_slots_array_recovery import recover, submit
        from mizar_ced_native_slots_analysis import config, worker
        from mizar_ced_loop_exit_analysis import config as parent, dataset, storage, training_sources
        with contextlib.redirect_stdout(io.StringIO()):
            assert submit.main(['--check-args']) == 0
        try:
            submit.main(['--help'])
        except SystemExit as exc:
            assert exc.code == 0
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            kwargs = ['--output-root', str(root/'output'), '--mmau-dir', str(root/'mmau'),
                      '--mmar-dir', str(root/'mmar')]
            args = recover.parser().parse_args(kwargs)
            with patch.object(parent, 'REMOTE', root):
                spec = parent.binding('mesh')
                spec['checkpoint'].parent.mkdir(parents=True, exist_ok=True)
                spec['checkpoint'].write_bytes(b'EXISTENCE_FIXTURE_NOT_WEIGHTS')
                sources = training_sources.manifest()
                profile = sources['targets']['mesh']
                contract = {'route': profile['route_variant'], 'code_sha256': profile['training_code_sha256'],
                    'recursive_model_source_sha256': sources['files']['code/RSmol/recursive_model_5_10x2_5_mesh.py']['sha256']}
                storage.write_json(spec['runtime_config'], {'mode': 'formal', 'route': profile['route_variant'],
                    'contract': contract, 'contract_sha256': storage.digest(contract)})
                for benchmark in ('mmau', 'mmar'):
                    paths = dataset.paths(args, benchmark)
                    for path in [paths.metadata_json, paths.evaluation_script,
                                 *([paths.parquet] if benchmark == 'mmau' else [])]:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b'EXISTENCE_FIXTURE_NOT_DATA')
                bound = worker.preflight(args)
                identity = {'schema': config.SCHEMA, 'target': 'mesh', 'protocol': config.PROTOCOL,
                    'binding': {k:str(v) if isinstance(v, Path) else v for k,v in bound.items()},
                    'sources': worker.source_identity(bound),
                    'checkpoint': storage.file_identity(spec['checkpoint']),
                    'runtime_config': storage.file_identity(spec['runtime_config'])}
                original = args.output_root/'mesh'
                storage.write_json(original/'run_config.json', identity)
                storage.write_json(original/'analysis_report.json', {'status':'PASS', 'questions':2000})
                assert recover.preflight(args) == identity
                fake_config = SimpleNamespace(ROOT=root/'submit')
                with patch.object(submit, 'config', fake_config), \
                        patch.object(submit.subprocess, 'run', return_value=SimpleNamespace(
                            returncode=0, stdout='EXPLICIT_MOCK_VC', stderr='')) as vc, \
                        contextlib.redirect_stdout(io.StringIO()):
                    assert submit.main(kwargs) == 0
                    assert vc.call_count == 1
                    command = vc.call_args.args[0]
                    assert command[command.index('-p')+1] == 'pdgpu-3090'
                    assert command[command.index('-g')+1] == '1'
                    assert '--target mesh' in command[-1]
                    broken = dict(identity)
                    broken['sources'] = {'wrong':'identity'}
                    storage.write_json(original/'run_config.json', broken)
                    vc.reset_mock()
                    try:
                        submit.main(kwargs)
                    except ValueError as exc:
                        assert 'sources differ' in str(exc)
                    else:
                        raise AssertionError('changed source must fail')
                    vc.assert_not_called()
            assert not any(name.split('.')[0] in {'numpy','torch','transformers','pyarrow'} for name in sys.modules)
        print('PASS_RECOVERY_STDLIB_REAL_PREFLIGHT_SINGLE3090_MOCK')
        '''
        output = stdlib_tests.StdlibSubmissionTests.isolated(self, script)
        self.assertIn('PASS_RECOVERY_STDLIB', output)


class RecoveryNativeTests(unittest.TestCase):
    def test_real_native_recomputation_recreates_identical_npz_bytes(self):
        import numpy as np
        import torch
        import test_mizar_ced_native_slots as native_tests
        from mizar_ced_native_slots_analysis import diagnostics, observer, regions
        torch.set_num_threads(1)
        record, tokenizer, ids, mask = native_tests.RegionAndStorageTests().fake_tokenizer()
        region_arrays, _audit = regions.build(tokenizer, record, ids, mask)
        with tempfile.TemporaryDirectory() as temporary, torch.inference_mode():
            root = Path(temporary)
            lm = native_tests.small_model('mesh', 'sdpa')
            prefix = torch.randn(1, 383, 16)
            previous = None
            for directory in (root/'original', root/'replayed'):
                arrays = dict(region_arrays)
                observations = []
                for condition in config.CONDITIONS:
                    value = prefix.clone()
                    if condition == 'silence':
                        value[:, :126] = .125  # Explicit small-model embedding fixture.
                    with observer.NativeObserver(lm, 'mesh') as seen:
                        lm(inputs_embeds=value, use_cache=False)
                    payload, observation, lenses = diagnostics.observe(seen, record,
                        region_arrays['region_masks'], full_trace=True)
                    arrays.update({condition+'/'+name: data for name, data in payload.items()})
                    observations.append((observation, lenses))
                row = {**record, 'array_artifact': artifacts.write(directory, record, arrays)}
                if previous is None:
                    previous = (row, observations)
                else:
                    self.assertEqual(previous[0]['array_artifact'], row['array_artifact'])
                    self.assertEqual(previous[1], observations)
                    artifacts.verify(directory, previous[0], inspect=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
