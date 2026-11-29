"""Full evaluator CPU controls. Model/GPU and official artifact admission are explicit fixtures."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from samsone_eval import arguments, benchmark, data, scoring, storage, submit
from samsone_stage1 import common, dataset

CACHE = ROOT/'.cache/samsone_eval_reference'
MODEL = dict(checkpoint_sha256='explicit_fixture_checkpoint', tokenizer={'fixture': True},
             whisper_config={'fixture': True}, text_config={'fixture': True}, feature_extractor_config={'fixture': True})
ENV = dict(status='ENVIRONMENT_READY', checks=[])


def generation(prompt):
    index = int(prompt.split('question ')[1].split('?')[0])
    text = ('a) red', '', 'red blue', 'b) blue')[index % 4]
    return dict(generated_text=text, generated_token_ids=[3, 0], prompt_token_ids=[7, 8],
                prefix={'shape': [1, 60, 16], 'sha256': 'explicit_fixture_prefix'}, stop_reason='eos_token')


class FullEvaluation(unittest.TestCase):
    def fixtures(self, folder, task):
        folder.mkdir(parents=True)
        audio = folder/'shared.wav'
        # The full runner resolves and fingerprints this real PCM file, while
        # generation in these 1000-row tests is an explicit CPU model fixture.
        import wave
        with wave.open(str(audio), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            stream.writeframes(b'\0\0'*200)
        records = [dict(id=f'id-{999-i}', audio_path='shared.wav', question=f'question {i}?',
                        choices=['red', '', 'blue'] if task == 'mmar' else ['red', 'blue'],
                        answer='red', task='sound', difficulty='easy', modality='sound',
                        category='Signal Layer', **{'sub-category': 'fixture'}) for i in range(1000)]
        meta = folder/'meta.json'
        meta.write_text(json.dumps(records), encoding='utf-8')
        scorer = folder/'evaluation.py'
        source = CACHE/f'{task}_evaluation.py'
        self.assertTrue(source.is_file(), f'Local acceptance needs official scorer cache: {source}')
        shutil.copyfile(source, scorer)
        mmau, mmar = dataset.helpers()
        expected = mmau.MMAU_EVALUATION_SHA256 if task == 'mmau' else mmar.MMAR_EVALUATION_SHA256
        self.assertEqual(common.file_sha(scorer), expected)
        argv = ['--benchmark', task, '--metadata-json', str(meta), '--audio-root', str(folder),
                '--evaluation-script', str(scorer), '--output-dir', str(folder/'out')]
        if task == 'mmau':
            import pyarrow as pa
            import pyarrow.parquet as pq
            path = folder/'test.parquet'
            rows = [dict(id=r['id'], question=r['question'], choices=r['choices'], answer=r['answer'],
                         audio={'bytes': audio.read_bytes(), 'path': None}) for r in reversed(records)]
            pq.write_table(pa.Table.from_pylist(rows), path)
            argv += ['--parquet', str(path)]
        return benchmark.parse_args(argv), records

    @contextlib.contextmanager
    def admitted(self, task, generate):
        mmau, mmar = dataset.helpers()
        module, name = (mmau, 'audit_mmau_v051525') if task == 'mmau' else (mmar, 'audit_mmar_artifacts')
        with patch.object(module, name, return_value={'status': 'PASS', 'fixture': 'synthetic metadata admission'}), \
             patch.object(benchmark.environment, 'check', return_value=ENV), \
             patch.object(benchmark.runtime, 'construct', return_value=(object(), MODEL)), \
             patch.object(benchmark.runtime, 'generate', side_effect=generate), \
             patch.dict(os.environ, {'PYTHONPATH': os.pathsep.join(sys.path)}), \
             contextlib.redirect_stdout(io.StringIO()):
            yield

    def test_full_1000_each_real_official_scorer_raw_predictions_and_input_order(self):
        with tempfile.TemporaryDirectory() as temp:
            for task in ('mmau', 'mmar'):
                with self.subTest(task=task):
                    args, records = self.fixtures(Path(temp)/task, task)
                    calls = []
                    def generate(_m, _paths, prompt, observers=True):
                        calls.append((prompt, observers))
                        return generation(prompt)
                    with self.admitted(task, generate):
                        result = benchmark.run(args)
                    self.assertEqual(result['status'], 'PASS', result)
                    self.assertEqual(result['rows_completed'], 1000)
                    self.assertEqual(len(calls), 1001)
                    self.assertEqual(result['official_evaluation']['reported_rows'], 1000)
                    self.assertEqual(result['official_evaluation']['total_accuracy_percent'], 25.0)
                    rows = storage.recover(args.output_dir/'raw_generations.jsonl')
                    expected_first = records[-1] if task == 'mmau' else records[0]
                    self.assertEqual(rows[0]['sample']['id'], expected_first['id'])
                    self.assertEqual(rows[0]['sample']['prompt'], dataset.helpers()[0].build_fixed_order_prompt(
                        expected_first['question'], expected_first['choices']))
                    if task == 'mmar':
                        self.assertIn('b)  c) blue', rows[0]['sample']['prompt'])
                    predictions = json.loads(Path(result['official_evaluation']['prediction_path']).read_text(encoding='utf-8'))
                    key = result['official_evaluation']['prediction_key']
                    self.assertEqual(predictions[0][key], 'a) red')
                    self.assertEqual(predictions[1][key], '')
                    self.assertEqual(predictions[2][key], 'red blue')
                    self.assertEqual(result['empty_answers'], 250)
                    self.assertTrue((args.output_dir/'official_evaluation.txt').is_file())
                    before = (args.output_dir/'evaluation_report.json').read_bytes()
                    raw = (args.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(task, lambda *a, **kw: self.fail('completed rows regenerated')):
                        resumed = benchmark.run(args)
                    self.assertEqual(resumed['status'], 'PASS', resumed)
                    self.assertEqual(resumed['rows_reused'], 1000)
                    self.assertEqual(raw, (args.output_dir/'raw_generations.jsonl').read_bytes())
                    changed = dict(MODEL, checkpoint_sha256='different_fixture_checkpoint')
                    before = (args.output_dir/'evaluation_report.json').read_bytes()
                    with self.admitted(task, lambda *a, **kw: self.fail('identity mismatch generated')):
                        with patch.object(benchmark.runtime, 'construct', return_value=(object(), changed)):
                            mismatch = benchmark.run(args)
                    self.assertEqual(mismatch['status'], 'FAILED')
                    self.assertEqual(mismatch['failed_phase'], 'claim_output')
                    self.assertIn('identity changed', mismatch['error'])
                    self.assertEqual(before, (args.output_dir/'evaluation_report.json').read_bytes())

    def test_interruption_13_rows_resumes_987_and_partial_tail_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            args, _ = self.fixtures(Path(temp)/'mmar', 'mmar')
            count = 0
            def interrupted(_m, _paths, prompt, observers=True):
                nonlocal count
                if observers:
                    count += 1
                    if count == 14:
                        raise RuntimeError('fixture interruption')
                return generation(prompt)
            with self.admitted('mmar', interrupted), patch.object(scoring, 'run', side_effect=AssertionError):
                first = benchmark.run(args)
            self.assertEqual(first['status'], 'FAILED')
            self.assertEqual(first['rows_completed'], 13)
            self.assertEqual(first['official_evaluation']['status'], 'NOT_RUN')
            with (args.output_dir/'raw_generations.jsonl').open('ab') as stream:
                stream.write(b'{"unfinished":')
            remaining = []
            def generate(_m, _paths, prompt, observers=True):
                remaining.append(prompt)
                return generation(prompt)
            with self.admitted('mmar', generate):
                final = benchmark.run(args)
            self.assertEqual(final['status'], 'PASS', final)
            self.assertEqual(final['rows_reused'], 13)
            self.assertEqual(len(remaining), 987)
            self.assertEqual(len(storage.recover(args.output_dir/'raw_generations.jsonl')), 1000)
            backups = list(args.output_dir.glob('raw_generations.jsonl.partial-*.bin'))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_bytes(), b'{"unfinished":')

    def test_journal_rejects_corrupt_rows_changed_catalog_and_conflicting_progress(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            catalog = [dict(row_index=i, id=str(i)) for i in range(3)]
            store = storage.Journal(folder, catalog)
            store.append(catalog[0], generation('question 0?'))
            store.append(catalog[1], generation('question 1?'))
            raw = store.path.read_bytes()
            store.progress.write_bytes(b'')  # Crash before progress append: raw remains authoritative.
            self.assertEqual(len(storage.Journal(folder, catalog).rows), 2)
            changed = copy.deepcopy(catalog)
            changed[0]['id'] = 'other'
            with self.assertRaisesRegex(ValueError, 'identity/content'):
                storage.Journal(folder, changed)
            progress = store.progress.read_bytes()
            store.progress.write_bytes(progress.replace(b'"id": "0"', b'"id": "x"'))
            with self.assertRaisesRegex(ValueError, 'progress conflicts'):
                storage.Journal(folder, catalog)
            store.progress.write_bytes(progress)
            store.path.write_bytes(raw+b'not-json\n')
            broken = store.path.read_bytes()
            with self.assertRaisesRegex(ValueError, 'corrupt complete'):
                storage.Journal(folder, catalog)
            self.assertEqual(broken, store.path.read_bytes())
            store.path.write_bytes(raw.replace(b'a) red', b'a) bad'))
            with self.assertRaisesRegex(ValueError, 'identity/content'):
                storage.Journal(folder, catalog)

    def test_official_artifact_admission_and_1000_row_coverage_are_required(self):
        with tempfile.TemporaryDirectory() as temp:
            args, _ = self.fixtures(Path(temp)/'mmau', 'mmau')
            mmau, _ = dataset.helpers()
            with patch.object(mmau, 'audit_mmau_v051525', return_value={'status': 'FAIL', 'reason': 'fixture'}):
                with self.assertRaisesRegex(ValueError, 'artifact audit'):
                    data.prepare(args)
            with self.admitted('mmau', lambda *a, **kw: self.fail('bad data generated')):
                with patch.object(data, 'iterate', return_value=iter([])):
                    # prepare must independently enforce complete catalogs too.
                    with self.assertRaises(ValueError):
                        data.prepare(args)

    def test_scorer_rejects_incomplete_predictions_wrong_total_and_accepts_hf_key(self):
        with tempfile.TemporaryDirectory() as temp:
            args, records = self.fixtures(Path(temp)/'mmar', 'mmar')
            args.output_dir.mkdir()
            rows = [dict(sample={'id': r['id']}, generation=generation(r['question'])) for r in records]
            with self.assertRaisesRegex(ValueError, '1000 completed'):
                scoring.materialize(records, rows[:-1], 'answer_prediction', 'mmar')
            source = args.evaluation_script.read_text()
            args.evaluation_script.write_text(source.replace("output_key = 'answer_prediction'", "output_key = 'model_prediction'"))
            self.assertEqual(scoring.prediction_key(args.evaluation_script), 'model_prediction')
            with patch.dict(os.environ, {'PYTHONPATH': os.pathsep.join(sys.path)}):
                self.assertEqual(scoring.run(args, records, rows)['total_accuracy_percent'], 25.0)
                args.evaluation_script.write_text("output_key='model_prediction'\nprint('Total Accuracy: 25.00% over 999 samples')\n")
                failed = scoring.run(args, records, rows)
            self.assertEqual(failed['status'], 'FAILED')
            self.assertEqual(failed['reported_rows'], 999)


class Submission(unittest.TestCase):
    def test_fixed_full_preview_and_quoted_command_forwarding(self):
        args = submit.parse_args(['all', '--check-args'])
        jobs = submit.planned(args)
        self.assertEqual([j.benchmark for j in jobs], ['mmau', 'mmar'])
        for job in jobs:
            command = submit.command(job, 'fixture')
            self.assertEqual([command[command.index(k)+1] for k in ('-p','-g','-c','-m','-n')],
                             ['pdgpu-4090','1','8','32G','1'])
            self.assertLess(len(command[command.index('-j')+1]), 60)
            resolved = benchmark.parse_args(submit.benchmark_argv(job))
            self.assertEqual(resolved.output_dir, job.output_dir)
            self.assertEqual(resolved.dtype, 'float32')
            self.assertIn('samsone134m_eval_fp32_v1', str(job.output_dir))
            self.assertEqual(job.evaluation_script,
                             job.dataset_dir/('evaluation.py' if job.benchmark == 'mmau' else 'code/evaluation.py'))
            self.assertEqual(arguments.protocol()['max_new_tokens'], 100)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            submit.parse_args(['all', '--evaluation-script', '/one-scorer'])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            benchmark.parse_args(['--benchmark', 'mmau', '--samples', '5'])
        job = submit.planned(submit.parse_args(['mmar', '--output-root', '/space dir/out', '--whisper-dir', '/space dir/config']))[0]
        self.assertIn('/space dir/config', shlex.split(submit.command(job, 'fixture')[-1]))

    def test_cpu_failure_blocks_vc_and_single_submission_failure_continues(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'report.json'
            with patch.object(submit.preflight, 'check', return_value={'status':'FAILED'}) as cpu, \
                 patch.object(submit.subprocess, 'run', side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['all', '--report', str(path)]), 1)
            self.assertEqual(cpu.call_count, 1)
            self.assertFalse(any(j['vc_attempted'] for j in json.loads(path.read_text())['jobs']))
            with patch.object(submit.preflight, 'check', return_value={'status':'READY_FOR_GPU'}) as cpu, \
                 patch.object(data, 'prepare', return_value=([], {'status':'PASS'}, [])), \
                 patch.object(scoring, 'prediction_key', return_value='fixture'), \
                 patch.object(submit.subprocess, 'run', side_effect=[
                     subprocess.CompletedProcess([],1,'','fixture rejection'), subprocess.CompletedProcess([],0,'fixture submitted','')]) as vc, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(['all', '--report', str(Path(temp)/'second.json')]), 1)
            self.assertEqual(cpu.call_count, 1)
            self.assertEqual(vc.call_count, 2)

    def test_real_bash_entry_preview_and_public_mode_help(self):
        bash = Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            bash = Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory(prefix='samsone full env ') as temp:
            folder = Path(temp)
            (folder/'etc/profile.d').mkdir(parents=True)
            python = sys.executable.replace('\\','/')
            (folder/'etc/profile.d/conda.sh').write_text(
                'conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                f'python() {{ "{python}" "$@"; }}\n')
            env = dict(os.environ, RSMOL_CONDA_BASE=folder.as_posix())
            env.pop('SAMSONE_CONDA_ENV', None)
            env['PYTHONPATH'] = os.pathsep.join(sys.path)
            result = subprocess.run([str(bash), str(common.ROOT/'run_samsone_eval_4090.sh'), 'all','--check-args'],
                                    capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            plans = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(len(plans), 2)
            self.assertTrue(all(p['protocol']['expected_rows'] == 1000 for p in plans))
            for mode in ('env','benchmark','submit'):
                result = subprocess.run([str(bash),str(arguments.PACKAGE/'run.sh'),mode,'--help'],
                                        capture_output=True,text=True,env=env)
                self.assertEqual(result.returncode,0,result.stderr)


if __name__ == '__main__':
    unittest.main()
