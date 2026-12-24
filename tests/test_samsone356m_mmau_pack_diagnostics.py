"""Synthetic result-pack regression; never production inference or measurements."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT if (ROOT/'code/RSmol/samsone_stage1').is_dir() else Path(r'C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge')
sys.path[:0] = [str(ROOT/'code/RSmol'), str(BRIDGE/'code/RSmol')]
from samsone_stage1 import common
from samsone356m_mmau_internal_analysis import config, pack, storage, binding_diagnostics


def folder():
    root = Path(os.environ.get('SAMSONE_TEST_ARTIFACTS', str(ROOT/'_test_artifacts')))/('PACK_FIXTURE_ONLY_'+uuid.uuid4().hex)
    root.mkdir(parents=True)
    return root


def header_fixture():
    root = folder()
    task = 't1_correct'
    directory = root/task/config.MODELS['t1']['run']/'step-4264'
    directory.mkdir(parents=True)
    row = dict(row_index=0, id='synthetic0', choices=['a', 'b', 'c', 'd'], gold_slot=1)
    rows = [dict(row, row_index=i, id='synthetic'+str(i)) for i in range(1000)]
    descriptions = [dict(token_ids=[1, 2], fixture_only=True)]*1000
    description_sha = common.sha(descriptions[0])
    views = [dict(row_index=i, shift=s, description=description_sha) for i in range(1000) for s in range(4)]
    plan = [dict(row_index=i, donor_row=(i+1) % 1000, encoded_sha256='fixture-content', valid_samples=100,
                 source_group='fixture-group', source_fold=0, audio_relative='fixture.wav') for i in range(1000)]
    bindings = dict(catalog=common.sha(rows), prompts=common.sha(descriptions), views=common.sha(views),
                    audio_plan=common.sha(plan), checkpoint='fixture-final-sha', source='SAVED_INFERENCE_SOURCE', assets='fixture-assets')
    cfg = binding_diagnostics.json_value(dict(task=task, protocol=config.protocol(), model_spec=config.MODELS['t1'],
                                            bindings=bindings, execution=dict(smoke_rows=0)))
    report = dict(status='PASS', identity_sha256=common.sha(cfg), smoke_only=False, requested_rows=1000,
                  model_state_unchanged=True, rows_completed=1000, expected_decisions=4000, decisions_completed=4000,
                  decisions_alias_reused=0, numerical_review_required=False)
    (directory/'questions.jsonl').write_text('FIXTURE_ONLY\n', encoding='utf-8')
    report['questions_sha256'] = common.file_sha(directory/'questions.jsonl')
    docs = {'run_config.json': cfg, 'analysis_report.json': report, 'input_catalog.json': rows,
            'prompts.json': descriptions, 'view_plan.json': views, 'audio_plan.json': plan,
            'query_plan.json': [], 'model_audit.json': dict(bindings=bindings, model=dict(checkpoint_sha256=bindings['checkpoint']))}
    for name, value in docs.items():
        common.write_json(directory/name, value)
    return root, directory, docs


class PackDiagnostics(unittest.TestCase):
    def test_valid_headers_pass_without_comparing_current_pack_source_to_old_inference_source(self):
        _, directory, docs = header_fixture()
        self.assertEqual(binding_diagnostics.header_issues(config, directory, 't1_correct', docs), [])
        self.assertEqual(docs['run_config.json']['bindings']['source'], 'SAVED_INFERENCE_SOURCE')

    def test_each_original_binding_gate_still_rejects_and_identifies_the_field(self):
        _, directory, docs = header_fixture()
        cases = [('task', 'run_config.task'), ('protocol', 'run_config.protocol.audio'),
            ('runtime', 'run_config.model_spec.runtime'), ('audit_bindings', 'model_audit.bindings.checkpoint'),
            ('checkpoint', 'bindings.checkpoint'), ('catalog', 'bindings.catalog'), ('prompts', 'bindings.prompts'),
            ('views', 'bindings.views'), ('audio_plan', 'bindings.audio_plan'), ('rows', 'input_catalog.rows'),
            ('status', 'analysis_report.status'), ('identity', 'analysis_report.identity_sha256'),
            ('smoke_cfg', 'run_config.execution.smoke_rows'), ('smoke_report', 'analysis_report.smoke_only'),
            ('requested', 'analysis_report.requested_rows'), ('state', 'analysis_report.model_state_unchanged'),
            ('questions', 'analysis_report.questions_sha256')]
        for kind, field in cases:
            broken = copy.deepcopy(docs)
            cfg, report = broken['run_config.json'], broken['analysis_report.json']
            if kind == 'task': cfg['task'] = 'wrong'
            elif kind == 'protocol': cfg['protocol']['audio'] = 'wrong-audio'
            elif kind == 'runtime': cfg['model_spec']['runtime'] = 'wrong.runtime'
            elif kind == 'audit_bindings': broken['model_audit.json']['bindings']['checkpoint'] = 'wrong'
            elif kind == 'checkpoint': broken['model_audit.json']['model']['checkpoint_sha256'] = 'wrong'
            elif kind in ('catalog', 'prompts', 'views', 'audio_plan'): cfg['bindings'][kind] = 'wrong'
            elif kind == 'rows': broken['input_catalog.json'].pop()
            elif kind == 'status': report['status'] = 'FAILED'
            elif kind == 'identity': report['identity_sha256'] = 'wrong'
            elif kind == 'smoke_cfg': cfg['execution']['smoke_rows'] = 3
            elif kind == 'smoke_report': report['smoke_only'] = True
            elif kind == 'requested': report['requested_rows'] = 3
            elif kind == 'state': report['model_state_unchanged'] = False
            elif kind == 'questions': report['questions_sha256'] = 'wrong'
            issues = binding_diagnostics.header_issues(config, directory, 't1_correct', broken)
            self.assertIn(field, {v['field'] for v in issues}, kind)
            for name, value in broken.items():
                common.write_json(directory/name, value)
            with self.assertRaisesRegex(ValueError, 'incomplete/changed output binding'):
                storage.complete(config, directory, 't1_correct')

    def test_diagnose_lists_all_six_and_preserves_worker_error_traceback_without_writes(self):
        root, directory, docs = header_fixture()
        report = docs['analysis_report.json']
        report.update(status='FAILED', rows_completed=619, decisions_completed=2476,
                      error='CUDA out of memory SYNTHETIC', traceback='FULL_WORKER_TRACEBACK_SYNTHETIC')
        common.write_json(directory/'analysis_report.json', report)
        before = {p.relative_to(root).as_posix(): common.file_sha(p) for p in root.rglob('*') if p.is_file()}
        with patch('sys.stdout', new_callable=io.StringIO) as stream:
            result = pack.main(['all', '--output-root', str(root), '--diagnose'])
        self.assertEqual(result, 1)
        diagnostic = json.loads(stream.getvalue())
        self.assertEqual(set(diagnostic['tasks']), set(config.TASKS))
        first = diagnostic['tasks']['t1_correct']
        self.assertEqual(first['summary']['rows_completed'], 619)
        self.assertEqual(first['traceback'], report['traceback'])
        self.assertIn('analysis_report.status', {v['field'] for v in first['issues']})
        self.assertIn('analysis_report.rows_completed', {v['field'] for v in first['issues']})
        after = {p.relative_to(root).as_posix(): common.file_sha(p) for p in root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(list(root.glob('*.tar.gz')))

    def test_changed_protocol_and_smoke_are_explained_without_modifying_saved_identity(self):
        root, directory, docs = header_fixture()
        docs['run_config.json']['protocol']['t1_provenance'] = 'previous-version-description'
        docs['analysis_report.json'].update(status='SMOKE_PASS', smoke_only=True, requested_rows=3, rows_completed=3)
        for name in ('run_config.json', 'analysis_report.json'):
            common.write_json(directory/name, docs[name])
        result = binding_diagnostics.diagnose(config, root, ['t1_correct'])
        fields = {v['field'] for v in result['tasks']['t1_correct']['issues']}
        self.assertIn('run_config.protocol.t1_provenance', fields)
        self.assertIn('analysis_report.smoke_only', fields)
        self.assertIn('analysis_report.status', fields)
        self.assertEqual(json.loads((directory/'analysis_report.json').read_text())['status'], 'SMOKE_PASS')

    def test_valid_synthetic1000_pack_still_validates_every_record_and_rejects_corruption(self):
        import torch
        from samsone356m_internal_common.engine import record
        root, directory, docs = header_fixture()
        lines, progress = [], []
        for i, row in enumerate(docs['input_catalog.json']):
            decisions, views = {}, {}
            for shift in range(4):
                order = list(range(shift, 4))+list(range(shift))
                view = dict(row, gold_slot=order.index(row['gold_slot']))
                decision = record(torch.arange(16, dtype=torch.float32), view, dict(candidate_ids=[1, 2, 3, 4]), order,
                                  'baseline', range(32), 32)
                decisions[f'r{shift:02d}/Baseline'] = decision
                views[f'r{shift:02d}'] = dict(order=order, prefix_sha256='SYNTHETIC_PREFIX',
                    description_sha256=common.sha(docs['prompts.json'][i]),
                    audit=dict(validation=dict(native_full=dict(fixture_only=True))))
            item = dict(row_index=i, id=row['id'], sample_sha256=common.sha(row), audio='correct', decisions=decisions,
                views=views, artifacts=[], input_provenance=dict(docs['audio_plan.json'][i], silence=False, input_row=i, target_row=i,
                    processed_waveform='SYNTHETIC_WAVE', processed_mask='SYNTHETIC_MASK', features={}, encoder_sha256='SYNTHETIC_ENCODER',
                    planned_valid_samples=100, audio_length=dict(policy='native_decoded_resampled_mono_crop_mask_v2',
                        header_estimated_valid_samples=100, actual_valid_samples=100, difference_samples=0)))
            item['record_sha256'] = common.sha(item)
            lines.append(json.dumps(item))
            progress.append(json.dumps(storage.Journal.event(item)))
        (directory/'questions.jsonl').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
        (directory/'progress.jsonl').write_text('\n'.join(progress)+'\n', encoding='utf-8', newline='\n')
        docs['analysis_report.json']['questions_sha256'] = common.file_sha(directory/'questions.jsonl')
        common.write_json(directory/'analysis_report.json', docs['analysis_report.json'])
        with patch('sys.stdout', new_callable=io.StringIO):
            self.assertEqual(pack.main(['t1_correct', '--output-root', str(root)]), 0)
        archive = root/(config.NAME+'_t1_correct_results.tar.gz')
        self.assertTrue(archive.is_file())
        fixture_archive = archive.with_name('FIXTURE_ONLY_'+archive.name)
        self.assertTrue(fixture_archive.resolve().is_relative_to(root.resolve()))
        archive.rename(fixture_archive)
        broken = json.loads(lines[0])
        broken['decisions']['r00/Baseline']['candidate_probabilities'][0] += .1
        broken.pop('record_sha256')
        broken['record_sha256'] = common.sha(broken)
        lines[0] = json.dumps(broken)
        (directory/'questions.jsonl').write_text('\n'.join(lines)+'\n', encoding='utf-8', newline='\n')
        docs['analysis_report.json']['questions_sha256'] = common.file_sha(directory/'questions.jsonl')
        common.write_json(directory/'analysis_report.json', docs['analysis_report.json'])
        with self.assertRaisesRegex(ValueError, 'saved decision disagrees'):
            storage.complete(config, directory, 't1_correct')

    def test_pack_import_does_not_load_model_libraries(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT/'code/RSmol'), str(BRIDGE/'code/RSmol'))))
        process = subprocess.run([sys.executable, '-B', '-c',
            'import sys; import samsone356m_mmau_internal_analysis.pack; print("torch" in sys.modules)'],
            env=env, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), 'False')


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PackDiagnostics))
    report = dict(status='PASS' if result.wasSuccessful() else 'FAILED', tests=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors),
                  synthetic1000_records_only=True, model_inference=False, production_results_modified=False)
    if os.environ.get('SAMSONE_TEST_REPORT'):
        Path(os.environ['SAMSONE_TEST_REPORT']).write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
