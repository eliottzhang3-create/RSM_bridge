"""Actual metadata/tokenizers and full orchestration; CUDA/Qwen/vc explicitly simulated."""
from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
import unittest
import uuid
from unittest.mock import patch

from test_audiomcq_cot3 import Area, BASH, TOKENIZER, READY, fixture_model, output, row
from audiomcq_cot3 import common as b, environment, prompt
from audiomcq_cot3.samsone_text import SamsoneText
from audiomcq_cot3_full_4x4090 import common as c, launch, merge, prepare, runtime, submit, worker
from audiomcq_cot3_full_4x4090.__main__ import main, parse_args

QWEN_ASSETS = Path('C:/Xlance/assets/Qwen4B')


class FakeOOM(RuntimeError):
    pass


class Generator:
    def __init__(self, qwen, *, fail=True, long=False, oom_cap=100, interrupt=None):
        self.qwen, self.fail, self.long = qwen, fail, long
        self.oom_cap, self.interrupt, self.calls, self.generated = oom_cap, interrupt, 0, 0
        self.audit = dict(fixture=True, device='NO_GPU')
        self.cleared, self.sizes = 0, []

    def generate_batch(self, messages):
        if self.interrupt is not None and self.calls == self.interrupt:
            raise RuntimeError('fixture interruption')
        self.calls += 1
        self.sizes.append(len(messages))
        if len(messages) > self.oom_cap:
            raise FakeOOM('fixture OOM')
        call_id = uuid.uuid4().hex
        results = []
        for msg in messages:
            source = b.parse_json(msg[1]['content'].split('INPUT JSON\n')[1].split('\n\nOUTPUT FORMAT')[0])
            invalid = self.fail and ('FAIL_ALWAYS' in source['question'] or
                      ('REPAIR_FIRST' in source['question'] and 'previous output was invalid' not in msg[1]['content']))
            value = output(self.long)
            value['removed_final_sentence'] = 'Therefore, the correct answer is "3.9s".'
            rendered = self.qwen.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            results.append(dict(text='invalid JSON' if invalid else json.dumps(value),
                generated_token_ids=[123, 151645], stopped_at_eos=True, output_tokens=2,
                input_tokens=len(self.qwen(rendered, add_special_tokens=False)['input_ids']),
                call_id=call_id, batch_size=len(messages), seconds=0.01, peak_allocated_bytes=123))
            self.generated += 1
        return results

    def is_oom(self, error): return isinstance(error, FakeOOM)
    def clear_oom(self): self.cleared += 1


class FullArea(Area):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.qwen = AutoTokenizer.from_pretrained(str(QWEN_ASSETS), local_files_only=True, trust_remote_code=False)
        cls.samsone = SamsoneText(TOKENIZER)

    def setUp(self):
        super().setUp()
        self.model = self.area / 'model'
        fixture_model(self.model)
        self.args = parse_args(['prepare', '--run-dir', str(self.area / 'run'), '--data-dir', str(self.data),
                                '--model-dir', str(self.model), '--tokenizer-dir', str(TOKENIZER)])

    def prepare(self):
        with redirect_stdout(io.StringIO()):
            return prepare.run(self.args, self.qwen, READY, self.samsone)

    def edit(self, source='Clotho', number=0, text='FAIL_ALWAYS'):
        path = self.data / f'AudioMCQ_{source}.jsonl'
        values = list(c.lines(path))
        values[number]['question'] += ' ' + text
        path.write_text(''.join(json.dumps(v, ensure_ascii=False) + '\n' for v in values), encoding='utf-8')

    def run_worker(self, rank, generator=None):
        generator = generator or Generator(self.qwen)
        with redirect_stdout(io.StringIO()):
            result = worker.run(self.args.run_dir, rank, lambda: generator, self.samsone, check_environment=False)
        return result, generator

    def finish(self):
        for rank in range(c.WORLD): self.run_worker(rank)
        return merge.run(self.args.run_dir, self.samsone)


class PreparationTests(FullArea):
    def test_actual_qwen_template_lengths_four_shards_and_prompt_identity(self):
        self.args.model_dir = QWEN_ASSETS
        report = self.prepare()
        self.assertEqual(report['status'], 'PREPARED')
        self.assertEqual(report['target_rows'], 35)
        config, prepared = c.load_run(self.args.run_dir, check_assets=True)
        tasks = [task for rank in range(c.WORLD) for task in c.lines(c.rank_dir(self.args.run_dir, rank) / 'tasks.jsonl')]
        self.assertEqual(sorted(t['eligible_index'] for t in tasks), list(range(35)))
        self.assertEqual([x['count'] for x in prepared['tasks']], [9, 9, 9, 8])
        with c.SourceReader(self.data) as reader:
            for task in tasks:
                original = reader.read(task)
                self.assertEqual(c.messages(original), prompt.messages(original))
                text = self.qwen.apply_chat_template(c.messages(original), tokenize=False, add_generation_prompt=True, enable_thinking=False)
                self.assertTrue(text.endswith('<think>\n\n</think>\n\n'))
                self.assertEqual(task['input_tokens'], len(self.qwen(text, add_special_tokens=False)['input_ids']))
        self.assertEqual(config['decoding']['batch_size'], 8)
        self.assertEqual(config['decoding']['step_body_limit'], 60)
        with patch.object(environment, 'check', return_value=READY):
            self.assertTrue(prepare.run(self.args)['reused'])

    def test_overflow_stops_before_gpu_and_keeps_input(self):
        self.args.max_input_tokens = 64
        before = b.file_sha(self.data / 'AudioMCQ_Clotho.jsonl')
        with self.assertRaisesRegex(ValueError, 'exceed limit'): self.prepare()
        self.assertEqual(len(list(c.lines(self.args.run_dir / 'input_overflow.jsonl'))), 35)
        self.assertFalse((self.args.run_dir / 'prepared.json').exists())
        self.assertEqual(before, b.file_sha(self.data / 'AudioMCQ_Clotho.jsonl'))

    def test_bad_audit_no_gpu_and_incomplete_preparation_preserved(self):
        path = self.data / 'AudioMCQ_Clotho.jsonl'
        with path.open('ab') as f: f.write(b'broken JSON\n')
        with self.assertRaisesRegex(ValueError, 'audit failed'): self.prepare()
        with self.assertRaisesRegex(ValueError, 'incomplete/unknown'): self.prepare()

    def test_task_frozen_prompt_preparation_and_config_tamper_refused(self):
        self.prepare()
        path = c.rank_dir(self.args.run_dir, 0) / 'tasks.jsonl'
        original = path.read_bytes(); path.write_bytes(original + b'\n')
        with self.assertRaisesRegex(ValueError, 'task file'): c.load_run(self.args.run_dir)
        path.write_bytes(original)
        prompt_path = self.args.run_dir / 'prompt.txt'; raw = prompt_path.read_bytes()
        prompt_path.write_bytes(raw + b'bad')
        with self.assertRaisesRegex(ValueError, 'prompt changed'): c.load_run(self.args.run_dir)
        prompt_path.write_bytes(raw)
        self.args.batch_size = 4
        with self.assertRaisesRegex(ValueError, 'decoding changed'): self.prepare()

    def test_fixed_two_hundred_review_and_authorized_filtering(self):
        for source in b.SOURCES:
            path = self.data / f'AudioMCQ_{source}.jsonl'
            values = [row(source, n) for n in range(35)]
            if source == 'Clotho': values.append(dict(row(source, 100), answer='unmatched'))
            path.write_text(''.join(json.dumps(v) + '\n' for v in values), encoding='utf-8')
        report = self.prepare()
        self.assertEqual((report['total_eligible'], report['filtered_rows']), (245, 1))
        _, prepared = c.load_run(self.args.run_dir)
        self.assertEqual(len(prepared['review_indices']), 200)
        self.assertEqual(len(set(prepared['review_indices'])), 200)


class FullFlowTests(FullArea):
    def test_full_pipeline_order_metadata_tokens_coverage_seal_zero_reload(self):
        self.prepare()
        result = self.finish()
        self.assertEqual(result['status'], 'FULL_PASS')
        rows = list(c.lines(self.args.run_dir / 'manifest.jsonl'))
        self.assertEqual(len(rows), 35)
        self.assertEqual([r['origin']['eligible_index'] for r in rows], list(range(35)))
        self.assertTrue(all(len(r['cot_steps']) == 3 for r in rows))
        self.assertTrue(all(r['structured_cot'] == 'DO NOT USE THIS FIELD' for r in rows))
        self.assertEqual(len(list(c.lines(self.args.run_dir / 'review_sample.jsonl'))), 35)
        report = b.read_json(self.args.run_dir / 'generation_report.json')
        self.assertEqual(report['coverage'], 'EXACT_ONCE')
        self.assertEqual(report['generation_attempts_this_run'], 35)
        for rank in range(c.WORLD):
            with redirect_stdout(io.StringIO()):
                resumed = worker.run(self.args.run_dir, rank, lambda: self.fail('completed worker must not load'),
                                     self.samsone, check_environment=False)
            self.assertFalse(resumed['model_loaded'])
        self.assertTrue(merge.verify(self.args.run_dir)['verified'])
        self.assertTrue(merge.run(self.args.run_dir, self.samsone)['verified'])

    def test_content_retry_failed_rows_and_truncation_are_accounted(self):
        self.edit(text='FAIL_ALWAYS')
        self.edit('TACOS', 1, 'REPAIR_FIRST')
        self.prepare()
        for rank in range(c.WORLD): self.run_worker(rank, Generator(self.qwen, long=True))
        result = merge.run(self.args.run_dir, self.samsone)
        self.assertEqual(result['status'], 'COMPLETED_WITH_FAILURES')
        self.assertEqual(result['counts'], {'OK': 34, 'FAILED': 1})
        report = b.read_json(self.args.run_dir / 'generation_report.json')
        self.assertEqual(report['generation_attempts_this_run'], 37)
        self.assertEqual(report['retried_rows_this_run'], 2)
        self.assertEqual(report['truncated_steps_by_stage']['audio_description_1'], 34)
        self.assertEqual(len(list(c.lines(self.args.run_dir / 'results.jsonl'))), 35)
        self.assertEqual(len(list(c.lines(self.args.run_dir / 'failed.jsonl'))), 1)

    def test_failed_only_repair_reuses_successes_and_preserves_parent(self):
        self.edit(text='FAIL_ALWAYS')
        self.prepare(); self.finish()
        parent = self.args.run_dir
        seal_before = b.file_sha(parent / 'manifest.seal.json')
        before = (parent / 'manifest.jsonl').read_bytes()
        self.args = parse_args(['prepare', '--run-dir', str(self.area / 'repair'), '--repair-from', str(parent),
            '--data-dir', str(self.data), '--model-dir', str(self.model), '--tokenizer-dir', str(TOKENIZER)])
        self.assertEqual(self.prepare()['target_rows'], 1)
        total_generated = 0
        for rank in range(c.WORLD):
            _, generator = self.run_worker(rank, Generator(self.qwen, fail=False))
            total_generated += generator.generated
        result = merge.run(self.args.run_dir, self.samsone)
        self.assertEqual(result['status'], 'FULL_PASS')
        report = b.read_json(self.args.run_dir / 'generation_report.json')
        self.assertEqual(report['processed_this_run'], 1)
        self.assertEqual(report['reused_parent_rows'], 34)
        self.assertEqual(report['generation_attempts_this_run'], 1)
        # rank0 comparison may produce one extra diagnostic; no successful parent is regenerated.
        self.assertLessEqual(total_generated, 2)
        self.assertEqual(b.file_sha(parent / 'manifest.seal.json'), seal_before)
        self.assertEqual((parent / 'manifest.jsonl').read_bytes(), before)
        parent_rows = list(c.lines(parent / 'manifest.jsonl'))
        new_rows = list(c.lines(self.args.run_dir / 'manifest.jsonl'))
        for old in parent_rows: self.assertEqual(old, new_rows[old['origin']['eligible_index']])
        new_lines = {b.parse_json(line)['origin']['eligible_index']: line
                     for line in (self.args.run_dir / 'manifest.jsonl').read_bytes().splitlines(keepends=True)}
        for line in (parent / 'manifest.jsonl').read_bytes().splitlines(keepends=True):
            self.assertEqual(line, new_lines[b.parse_json(line)['origin']['eligible_index']])
        self.assertTrue(merge.verify(self.args.run_dir)['verified'])

    def test_missing_extra_corrupt_batches_and_drift_are_rejected(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'missing immutable batch'): merge.run(self.args.run_dir, self.samsone)
        self.run_worker(0)
        batch = c.batch_paths(c.rank_dir(self.args.run_dir, 0) / 'batches')[0]
        raw = batch.read_bytes(); batch.write_bytes(raw.replace(b'question_analysis', b'question_analysiX', 1))
        with self.assertRaisesRegex(ValueError, 'checksum'): self.run_worker(0)
        batch.write_bytes(raw)
        extra = batch.with_name('batch_99999999.json'); extra.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'unknown batch'): self.run_worker(0)
        extra.unlink()
        source = self.data / 'AudioMCQ_AudioCaps.jsonl'; source.write_bytes(source.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'source metadata changed'): merge.run(self.args.run_dir, self.samsone)

    def test_progress_ahead_is_rejected_and_trailing_temp_is_preserved(self):
        self.prepare(); self.run_worker(0)
        folder = c.rank_dir(self.args.run_dir, 0)
        temp = folder / 'batches/batch_00000001.json.999.tmp'; temp.write_bytes(b'{interrupted')
        self.run_worker(0)
        self.assertEqual(temp.read_bytes(), b'{interrupted')
        data = b.read_json(folder / 'progress.json'); data['rows_completed'] = 100
        b.write_json(folder / 'progress.json', data)
        with self.assertRaisesRegex(ValueError, 'progress identity/count'): self.run_worker(0)

    def test_raw_catalog_detects_changed_generation_after_final_seal(self):
        self.prepare(); self.finish()
        path = c.batch_paths(c.rank_dir(self.args.run_dir, 0) / 'batches')[0]
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'raw generation batch changed'): merge.verify(self.args.run_dir)

    def test_repair_ancestry_verifies_all_earlier_raw_generations(self):
        self.edit(text='FAIL_ALWAYS'); self.prepare(); self.finish()
        ancestor = self.args.run_dir
        self.args = parse_args(['prepare', '--run-dir', str(self.area / 'repair'), '--repair-from', str(ancestor),
            '--data-dir', str(self.data), '--model-dir', str(self.model), '--tokenizer-dir', str(TOKENIZER)])
        self.prepare(); self.finish()
        config, _ = c.load_run(self.args.run_dir)
        c.verify_ancestry(config, check_raw=True)
        path = c.batch_paths(c.rank_dir(ancestor, 0) / 'batches')[0]
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'raw generation batch changed'):
            c.verify_ancestry(config, check_raw=True)

    def test_interrupted_worker_commits_batch_and_only_regenerates_missing(self):
        # Enough rank0 tasks to cross startup and test a later interruption.
        for source in b.SOURCES:
            path = self.data / f'AudioMCQ_{source}.jsonl'
            path.write_text(''.join(json.dumps(row(source, n)) + '\n' for n in range(24)), encoding='utf-8')
        self.prepare()
        with self.assertRaisesRegex(RuntimeError, 'interruption'): self.run_worker(1, Generator(self.qwen, interrupt=1))
        folder = c.rank_dir(self.args.run_dir, 1)
        self.assertEqual(len(c.batch_paths(folder / 'batches')), 1)
        first = c.batch_paths(folder / 'batches')[0].read_bytes()
        _, resumed = self.run_worker(1)
        self.assertEqual(resumed.generated, 34)
        self.assertEqual(c.batch_paths(folder / 'batches')[0].read_bytes(), first)

    def test_oom_split_preserves_order_and_does_not_consume_content_attempt(self):
        self.prepare()
        _, generator = self.run_worker(1, Generator(self.qwen, oom_cap=2))
        self.assertGreater(generator.cleared, 0)
        for path in c.batch_paths(c.rank_dir(self.args.run_dir, 1) / 'batches'):
            for record in b.read_json(path)['records']:
                self.assertEqual(len(record['attempts']), 1)
                generation = record['attempts'][0]['generation']
                self.assertLessEqual(generation['batch_size'], 2)
                self.assertGreaterEqual(generation.get('oom_split_levels', 0), 0)
        self.assertTrue(any(r['attempts'][0]['generation'].get('oom_split_levels', 0) > 0
                            for p in c.batch_paths(c.rank_dir(self.args.run_dir, 1) / 'batches')
                            for r in b.read_json(p)['records']))
        with self.assertRaises(FakeOOM): runtime.generate_safe(Generator(self.qwen, oom_cap=0), [c.messages(row())])


class RuntimeTests(unittest.TestCase):
    def test_first_eos_per_row_ignores_pad_and_distinguishes_generation_limit(self):
        self.assertEqual(runtime.generated_suffix([7, 9, 0, 0], {9}), ([7, 9], True))
        self.assertEqual(runtime.generated_suffix([7, 8, 9], {9}), ([7, 8, 9], True))
        self.assertEqual(runtime.generated_suffix([7, 8, 0, 0], {9}), ([7, 8, 0, 0], False))
        self.assertEqual(runtime.generated_suffix([9, 0], {9}), ([9], True))

    def test_real_batch_wrapper_left_mask_width_eos_and_order_interface(self):
        calls = {}
        class Value:
            def __init__(self, values, shape=None): self.values, self.shape = values, shape
            def to(self, device): calls['device'] = device; return self
            def sum(self, dim): self.assert_dim = dim; return Value([2, 4])
            def tolist(self): return self.values
            def __getitem__(self, key): calls['slice'] = key; return Value([[101, 9, 0], [102, 103, 9]])
        class Tok:
            def apply_chat_template(self, messages, **kw): calls.setdefault('templates', []).append(kw); return 'text'
            def __call__(self, texts, **kw):
                calls['tokenize'] = kw
                return {'input_ids': Value(None, (2, 4)), 'attention_mask': Value([[0, 0, 1, 1], [1, 1, 1, 1]])}
            def decode(self, ids, **kw): return str(ids)
        from contextlib import nullcontext
        gen = runtime.BatchQwen.__new__(runtime.BatchQwen)
        gen.tokenizer = Tok(); gen.max_input_tokens = 4
        gen.config = types.SimpleNamespace(eos_token_id=9)
        def generate(**kw): calls['generate'] = kw; return Value(None)
        gen.model = types.SimpleNamespace(generate=generate)
        gen.torch = types.SimpleNamespace(inference_mode=nullcontext,
            cuda=types.SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda n: None,
                                       max_memory_allocated=lambda n: 99))
        results = gen.generate_batch([[], []])
        self.assertEqual([r['generated_token_ids'] for r in results], [[101, 9], [102, 103, 9]])
        self.assertEqual([r['input_tokens'] for r in results], [2, 4])
        self.assertEqual(calls['slice'], (slice(None), slice(4, None)))
        self.assertTrue(calls['tokenize']['padding'])
        self.assertFalse(calls['tokenize']['truncation'])
        self.assertIn('attention_mask', calls['generate'])
        self.assertTrue(all(not x['enable_thinking'] for x in calls['templates']))
        gen.max_input_tokens = 3
        with self.assertRaisesRegex(ValueError, 'never truncated'): gen.generate_batch([[], []])


class SubmitTests(FullArea):
    def test_preview_asset_free_exact_four_gpu_resources_quoted_paths(self):
        args = parse_args(['submit', '--run-dir', '/path with spaces/run', '--check-args'])
        with patch.object(prepare, 'run', side_effect=AssertionError('no asset reads')):
            result = submit.run(args)
        import shlex
        cmd = result['command']
        self.assertEqual([cmd[cmd.index(k) + 1] for k in ('-p', '-g', '-c', '-m', '-n')], ['pdgpu-4090', '4', '32', '128G', '1'])
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(c.OUTPUT.name, 'audiomcq_cot3_full_4x4090_v1')
        self.assertIn(str(args.run_dir), shlex.split(cmd[-1]))

    def test_cpu_failure_or_preflight_never_submits_and_env_is_forwarded(self):
        self.args.report = self.area / 'cpu_fail.json'
        with patch.object(prepare, 'run', side_effect=ValueError('CPU failure')), patch.object(submit.subprocess, 'run') as vc:
            self.assertFalse(submit.run(self.args)['vc_attempted']); vc.assert_not_called()
        self.args.report = self.area / 'preflight.json'; self.args.preflight_only = True
        with patch.object(prepare, 'run', return_value={'status': 'PREPARED'}), patch.dict(os.environ, CONDA_PREFIX='/selected env'), patch.object(submit.subprocess, 'run') as vc:
            self.assertEqual(submit.run(self.args)['status'], 'PREPARED'); vc.assert_not_called()
        self.args.report = self.area / 'submitted.json'; self.args.preflight_only = False
        with patch.object(prepare, 'run', return_value={'status': 'PREPARED'}), patch.dict(os.environ, CONDA_PREFIX='/selected env', CUDA_VISIBLE_DEVICES=''), \
             patch.object(submit.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='fixture', stderr='')) as vc:
            self.assertEqual(submit.run(self.args)['status'], 'SUBMITTED')
        self.assertEqual(vc.call_count, 1)
        self.assertNotIn('CUDA_VISIBLE_DEVICES', vc.call_args.kwargs['env'])
        self.assertIn('AUDIOMCQ_COT3_ENV=/selected env', vc.call_args.args[0][-1])


class LauncherTests(FullArea):
    def test_eight_visible_gpus_refused_before_any_worker_is_launched(self):
        self.prepare()
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 8))
        with patch.dict(sys.modules, torch=torch), patch.object(launch.subprocess, 'Popen') as start:
            with self.assertRaisesRegex(RuntimeError, 'exactly four'):
                launch.run(self.args)
            start.assert_not_called()

    def test_four_rank_contract_rejects_eight_rank_config_even_if_resealed(self):
        self.prepare()
        path = self.args.run_dir / 'run_config.json'
        config = b.unseal(b.read_json(path))
        config['world_size'] = 8
        b.write_json(path, b.seal(config))
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            c.load_run(self.args.run_dir)

    def test_four_scheduler_devices_isolated_and_single_coordinator_release(self):
        self.prepare()
        config, _ = c.load_run(self.args.run_dir)
        launches = []
        class Process:
            def __init__(self, argv, **kw):
                rank = int(argv[argv.index('--rank') + 1]); launches.append((argv, kw))
                b.write_json(c.rank_dir(self_outer.args.run_dir, rank) / 'startup_ready.json', dict(run_sha256=config['sha256']))
                b.write_json(c.rank_dir(self_outer.args.run_dir, rank) / 'worker_report.json', dict(rows=0))
            def poll(self): return 0
        self_outer = self
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 4))
        with patch.dict(sys.modules, torch=torch), patch.dict(os.environ, CUDA_VISIBLE_DEVICES='GPU-a,GPU-b,GPU-c,GPU-d'), \
             patch.object(launch.subprocess, 'Popen', Process), patch.object(merge, 'run', return_value={'status': 'FIXTURE'}):
            launch.run(self.args)
        self.assertEqual(len(launches), 4)
        self.assertEqual([kw['env']['CUDA_VISIBLE_DEVICES'] for _, kw in launches], ['GPU-' + x for x in 'abcd'])
        self.assertTrue((self.args.run_dir / 'continue_workers.json').exists())

    def test_one_worker_failure_terminates_peers_and_preserves_logs(self):
        self.prepare(); instances = []
        class Process:
            def __init__(self, argv, **kw): self.rank = len(instances); self.stopped = False; instances.append(self)
            def poll(self): return 2 if self.rank == 0 else (0 if self.stopped else None)
            def terminate(self): self.stopped = True
            def wait(self, timeout): return self.poll()
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 4))
        with patch.dict(sys.modules, torch=torch), patch.dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2,3'), \
             patch.object(launch.subprocess, 'Popen', Process), self.assertRaisesRegex(RuntimeError, 'worker failed'):
            launch.run(self.args)
        self.assertTrue(all(p.stopped for p in instances[1:]))
        self.assertTrue((self.args.run_dir / 'launch_failure.json').exists())


class EntrypointTests(Area):
    def test_sigterm_unwinds_the_worker_lock_scope(self):
        import signal
        path = self.area / 'worker.lock'
        with self.assertRaises(SystemExit), c.termination_guard(), b.lock(path):
            self.assertTrue(path.exists())
            signal.raise_signal(signal.SIGTERM)
        self.assertFalse(path.exists())

    def test_python310_bash_syntax_and_cli_preview(self):
        for p in [*c.PACKAGE.glob('*.py'), Path(__file__), Path(__file__).with_name('validate_audiomcq_cot3_full_4x4090.py')]:
            ast.parse(p.read_text(encoding='utf-8'), feature_version=(3, 10))
        for p in (c.PACKAGE / 'run.sh', c.ROOT / 'run_audiomcq_cot3_full_4x4090.sh'):
            self.assertNotIn(b'\r', p.read_bytes())
            done = subprocess.run([str(BASH), '-n', str(p)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
        with redirect_stdout(io.StringIO()): self.assertEqual(main(['submit', '--check-args']), 0)
        blocks = re.findall(r'```bash\n(.*?)```', (c.PACKAGE / 'README.md').read_text(encoding='utf-8'), re.S)
        self.assertGreaterEqual(len(blocks), 6)
        for block in blocks:
            done = subprocess.run([str(BASH), '-n'], input=block, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_preview_without_site_packages_never_imports_torch_or_tokenizers(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
from audiomcq_cot3_full_4x4090.__main__ import main
assert main(['submit','--check-args']) == 0
assert not any(n in sys.modules for n in ('torch','transformers','tokenizers','numpy'))
"""
        done = subprocess.run([sys.executable, '-B', '-S', '-c', code, str(c.ROOT)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_actual_bash_cpu_hidden_launch_gpu_preserved_and_spaces(self):
        base = self.area / 'conda base'; profile = base / 'etc/profile.d/conda.sh'; profile.parent.mkdir(parents=True)
        profile.write_text('conda() { export CONDA_PREFIX="/fixture/$2"; }\n', encoding='utf-8')
        binaries = self.area / 'bin'; binaries.mkdir()
        fake = binaries / 'python'
        fake.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$CAPTURE"\nprintf "%s" "$CUDA_VISIBLE_DEVICES" > "$MASK"\n', encoding='utf-8')
        fake.chmod(0o755)
        env = dict(os.environ, RSMOL_CONDA_BASE=str(base), CAPTURE=str(self.area / 'args'), MASK=str(self.area / 'mask'),
                   PATH=str(binaries) + os.pathsep + os.environ['PATH'], CUDA_VISIBLE_DEVICES='0,1,2,3')
        for mode in ('prepare', 'launch', 'worker', 'merge', 'verify'):
            done = subprocess.run([str(BASH), str(c.PACKAGE / 'run.sh'), mode, '--run-dir', '/space dir/run'], env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn('/space dir/run', (self.area / 'args').read_bytes().decode().split('\0'))
            self.assertEqual((self.area / 'mask').read_text(), '0,1,2,3' if mode in ('launch', 'worker') else '')
        done = subprocess.run([str(BASH), str(c.ROOT / 'run_audiomcq_cot3_full_4x4090.sh'),
                               '--run-dir', '/space dir/run', '--check-args'], env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        arguments = (self.area / 'args').read_bytes().decode().split('\0')
        self.assertIn('audiomcq_cot3_full_4x4090', arguments)
        self.assertIn('submit', arguments)
        self.assertEqual((self.area / 'mask').read_text(), '')


if __name__ == '__main__': unittest.main(verbosity=2)
