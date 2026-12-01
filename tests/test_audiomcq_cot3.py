"""Real metadata/tokenizer tests; Qwen, conda and vc fixtures never exercise a GPU."""
from __future__ import annotations

import ast
from contextlib import nullcontext, redirect_stdout
import copy
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code/RSmol'))
from audiomcq_cot3 import audit, common as c, environment, pilot, prompt, submit
from audiomcq_cot3.__main__ import parser
from audiomcq_cot3.samsone_text import SamsoneText, normalize

TOKENIZER = Path(c.read_json(c.ROOT / 'samsone_stage1/upstream_manifest.json')['local_reference']) / 'android/app/src/main/assets'
BASH = Path('C:/Program Files/Git/bin/bash.exe') if os.name == 'nt' else Path('/bin/bash')
FINAL = 'Since these sounds match the reading activity, that is the best choice.'
COT = ('This sound question asks what happens while a person reads. '
       'The person sighs while turning pages. The correct answer is pages turning with a sigh. ' + FINAL)


def row(source='Clotho', number=0):
    return dict(source_dataset=source, id='recording_' + str(number // 2), question_type='sound',
                audio_path='not_downloaded/audio.wav', question=f'Which sound occurs during reading {number}?',
                choices=['Music', 'A door', 'Typing', 'Pages turning with a sigh'],
                answer='Pages turning with a sigh', structured_cot='DO NOT USE THIS FIELD',
                unstructured_cot=COT, **{'audio-contribution': 'weak'})


def output(long=False):
    return dict(removed_final_sentence=FINAL, steps=[
        dict(stage=c.STAGES[0], text='This sound question asks what happens while a person reads.'),
        dict(stage=c.STAGES[1], text=('The person sighs. ' * 50 if long else 'The person sighs while turning pages.')),
        dict(stage=c.STAGES[2], text='The correct answer is pages turning with a sigh.')])


def fixture_data(directory):
    directory.mkdir()
    for source in c.SOURCES:
        # Original byte offsets must also work for UTF-8, embedded quotes and CRLF.
        values = [row(source, n) for n in range(5)]
        values[0]['question'] += ' "quoted" café'
        (directory / f'AudioMCQ_{source}.jsonl').write_bytes(
            b'\r\n'.join(json.dumps(v, ensure_ascii=False).encode() for v in values) + b'\r\n')


def fixture_model(directory):
    directory.mkdir()
    c.write_json(directory / 'config.json', dict(model_type='qwen3_5', architectures=['Qwen3_5ForConditionalGeneration'],
                                               text_config=dict(hidden_size=2560, num_hidden_layers=32)))
    c.write_json(directory / 'model.safetensors.index.json', dict(weight_map={'fixture.weight': 'fixture.safetensors'}))
    for name in ('tokenizer.json', 'tokenizer_config.json'):
        c.write_json(directory / name, {})
    (directory / 'chat_template.jinja').write_text('fixture', encoding='utf-8')
    (directory / 'fixture.safetensors').write_bytes(b'NOT_REAL_MODEL_WEIGHTS')


READY = dict(status='CPU_READY', checks=[dict(component='fixture', version='interface-only')])


class Area(unittest.TestCase):
    def setUp(self):
        base = ROOT / 'outputs/audiomcq_cot3_tests'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.area = Path(self.temp.name)
        self.data, self.folder = self.area / 'data', self.area / 'audit'
        fixture_data(self.data)

    def prepare(self):
        return audit.prepare(self.data, self.folder, progress_every=0)


class AuditTests(Area):
    def test_all_sources_offsets_order_determinism_readonly_reuse(self):
        manifest = self.prepare()
        self.assertEqual(manifest['rows'], 35)
        checked, selection = audit.verify(self.folder, self.data)
        self.assertEqual(checked, manifest)
        self.assertEqual(len(selection), 20)
        self.assertEqual([e['global_index'] for e in selection], sorted(e['global_index'] for e in selection))
        for source in c.SOURCES:
            self.assertEqual(sum(e['source_dataset'] == source for e in selection), 2 if source == 'TACOS' else 3)
        for e in selection:
            self.assertEqual(audit.read_record(self.data, e)['id'], e['id'])
        before = {p.name: (c.file_sha(p), p.stat().st_mtime_ns) for p in self.folder.iterdir()}
        self.assertEqual(self.prepare(), manifest)
        self.assertEqual(before, {p.name: (c.file_sha(p), p.stat().st_mtime_ns) for p in self.folder.iterdir()})
        audit.prepare(self.data, self.area / 'second', progress_every=0)
        self.assertEqual(selection, c.read_json(self.area / 'second/pilot_selection.json'))

    def test_exact_duplicates_retained_but_shared_recording_questions_valid(self):
        path = self.data / 'AudioMCQ_Clotho.jsonl'
        with path.open('ab') as f:
            f.write(path.read_bytes().splitlines(keepends=True)[1])
        self.prepare()
        report = c.read_json(self.folder / 'audit_report.json')
        self.assertEqual(report['rows'], 36)
        self.assertEqual(report['issues']['exact_duplicate_rows'], 1)
        self.assertEqual(report['issues']['errors'], 0)

    def test_bad_json_missing_cot_answer_conflict_all_reported_without_publication(self):
        path = self.data / 'AudioMCQ_Clotho.jsonl'
        no_cot = row(); del no_cot['unstructured_cot']
        wrong_answer = dict(row(), answer='not a choice')
        with path.open('ab') as f:
            f.write(b'{"unescaped": "say "hello""}\n')
            f.write((audit.json_line(no_cot) + audit.json_line(wrong_answer)).encode())
        report = self.prepare()
        self.assertEqual(report['status'], 'AUDIT_FAILED')
        self.assertEqual(report['rows'], 38)
        self.assertEqual(report['issues']['errors'], 2)
        self.assertEqual(report['filtered_rows'], 1)
        self.assertEqual(report['eligible_rows'], 35)
        self.assertEqual(report['invalid_rows'], 2)
        self.assertEqual(len((self.folder / 'index.jsonl').read_text().splitlines()), 38)
        self.assertFalse((self.folder / 'manifest.json').exists())
        with self.assertRaises(FileNotFoundError): self.prepare()

    def test_fifty_six_answer_mismatches_filtered_original_bytes_preserved(self):
        path = self.data / 'AudioMCQ_AudioCaps.jsonl'
        with path.open('ab') as stream:
            for number in range(56):
                stream.write(json.dumps(dict(row('AudioCaps', number + 100), answer='unmatched answer')).encode() + b'\n')
        before = {p.name: c.file_sha(p) for p in self.data.iterdir()}
        manifest = self.prepare()
        self.assertEqual(manifest['status'], 'AUDIT_PASS')
        self.assertEqual((manifest['rows'], manifest['eligible_rows'], manifest['filtered_rows'], manifest['invalid_rows']),
                         (91, 35, 56, 0))
        report = c.read_json(self.folder / 'audit_report.json')
        self.assertEqual(report['issues']['errors'], 0)
        self.assertEqual(report['issues']['filtered_answer_choice_mismatch'], 56)
        records = [c.parse_json(line) for line in (self.folder / 'index.jsonl').read_text(encoding='utf-8').splitlines()]
        filtered = [c.parse_json(line) for line in (self.folder / 'filtered_rows.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(filtered), 56)
        self.assertEqual(sum(r['status'] == 'FILTERED' for r in records), 56)
        self.assertTrue(all(r['answer_match_count'] == 0 for r in filtered))
        self.assertTrue(all(r['filter_reason'] == 'answer_choice_not_unique' for r in filtered))
        _, entries = audit.verify(self.folder, self.data)
        self.assertEqual(len(entries), 20)
        self.assertTrue(all(e['status'] == 'VALID' for e in entries))
        self.assertTrue(all(e['sample_key'] not in {x['sample_key'] for x in filtered} for e in entries))
        with self.assertRaisesRegex(ValueError, 'only eligible'): audit.read_record(self.data, filtered[0])
        self.assertEqual(before, {p.name: c.file_sha(p) for p in self.data.iterdir()})
        audit.prepare(self.data, self.area / 'second', progress_every=0)
        self.assertEqual(entries, c.read_json(self.area / 'second/pilot_selection.json'))
        (self.folder / 'filtered_rows.jsonl').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'artifact content changed'): audit.verify(self.folder, self.data)

    def test_ambiguous_answer_filtered_but_other_schema_errors_are_not_masked(self):
        path = self.data / 'AudioMCQ_Clotho.jsonl'
        ambiguous = dict(row(), choices=['Pages turning with a sigh'] * 2 + ['Music', 'Typing'])
        with path.open('ab') as stream: stream.write(audit.json_line(ambiguous).encode())
        self.assertEqual(self.prepare()['status'], 'AUDIT_PASS')
        filtered = c.parse_json((self.folder / 'filtered_rows.jsonl').read_text(encoding='utf-8'))
        self.assertEqual(filtered['answer_match_count'], 2)
        invalid = dict(ambiguous, audio_contribution='strong')
        with self.assertRaisesRegex(ValueError, 'conflicting') as caught: audit.validate(invalid, 'Clotho')
        self.assertNotIsInstance(caught.exception, audit.AnswerChoiceMismatch)

    def test_source_and_artifact_tamper_rejected(self):
        self.prepare()
        path = self.data / 'AudioMCQ_Clotho.jsonl'
        before = path.read_bytes()
        path.write_bytes(before.replace(b'Typing', b'Typinx'))
        with self.assertRaisesRegex(ValueError, 'source metadata changed'): audit.verify(self.folder, self.data)
        path.write_bytes(before)
        index = self.folder / 'index.jsonl'
        index.write_bytes(index.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'artifact content changed'): audit.verify(self.folder, self.data)

    def test_missing_source_no_output_and_changed_seed_refused(self):
        self.prepare()
        with self.assertRaisesRegex(ValueError, 'seed changed'): audit.prepare(self.data, self.folder, seed=2)
        (self.data / 'AudioMCQ_TACOS.jsonl').unlink()
        with self.assertRaises(FileNotFoundError): audit.prepare(self.data, self.area / 'missing')
        self.assertFalse((self.area / 'missing').exists())

    def test_schema_and_json_strictness_preserve_opaque_ids(self):
        self.assertEqual(audit.validate(dict(row(), id=123), 'Clotho'), 'weak')
        for bad in (dict(row(), id=True), dict(row(), choices=['same'] * 4),
                    dict(row(), audio_contribution='strong'), dict(row(), source_dataset='other')):
            with self.assertRaises(ValueError): audit.validate(bad, 'Clotho')
        for text in ('{"a":1,"a":2}', '{"a":NaN}'):
            with self.assertRaises(ValueError): c.parse_json(text)

    def test_stdlib_cpu_cli_runs_without_ml_packages_or_audio(self):
        source = """
import sys
sys.path.insert(0, sys.argv[1])
from audiomcq_cot3.__main__ import main
assert main(['audit','--data-dir',sys.argv[2],'--audit-dir',sys.argv[3],'--progress-every','0']) == 0
assert main(['verify','--data-dir',sys.argv[2],'--audit-dir',sys.argv[3]]) == 0
assert not any(n in sys.modules for n in ('torch','transformers','tokenizers','soundfile','numpy'))
import os
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
"""
        done = subprocess.run([sys.executable, '-B', '-S', '-c', source, str(c.ROOT), str(self.data), str(self.folder)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


class TextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fail, do not silently skip, if the already available official asset disappears.
        cls.text = SamsoneText(TOKENIZER)

    def test_native_normalization_parity(self):
        from samsone_s2_full_finetune.native_preprocessing import (
            TextPreprocessorPipeline, ToLowerCase, RemoveExcessiveWhitespace, RemoveNonLatin, RemoveRepeatedSpecialChars)
        native = TextPreprocessorPipeline([ToLowerCase(), RemoveExcessiveWhitespace(), RemoveNonLatin(), RemoveRepeatedSpecialChars()])
        for source in ('ABC    D\n\t  E --- #### café 你好', COT, ' A  B   C\nD'):
            self.assertEqual(normalize(source), native(source))

    def test_exact_60_prefix_native_mapping_no_eos_or_header(self):
        for words in (10, 60, 61, 200):
            source = 'The person sighs. ' * words
            ids = self.text.tokenizer.encode(normalize(source), add_special_tokens=False).ids
            result = self.text.truncate(source)
            self.assertEqual(result['base_token_ids'], ids[:60])
            self.assertEqual(result['token_ids'], [self.text.reverse[t] for t in ids[:60]])
            self.assertEqual(result['tokens_before_truncation'], len(ids))
            self.assertEqual(result['truncated'], len(ids) > 60)
            self.assertLessEqual(result['tokens'], 60)
            self.assertEqual(result['original_generated_text'], source)
        ids = self.text.tokenizer.encode('The person sighs. ' * 50, add_special_tokens=False).ids
        for count in (60, 61):
            text = self.text.tokenizer.decode(ids[:count], skip_special_tokens=False)
            result = self.text.truncate(text)
            self.assertEqual(result['tokens_before_truncation'], count)
            self.assertEqual(result['tokens'], 60)
            self.assertEqual(result['truncated'], count == 61)

    def test_empty_eos_and_unmapped_even_after_retained_prefix_rejected(self):
        for source in ('你好', '<|endoftext|>', 'The person sighs. ' * 60 + '<|endoftext|>'):
            with self.assertRaises(ValueError): self.text.truncate(source)
        ids = self.text.tokenizer.encode('The person sighs. ' * 60 + ' book', add_special_tokens=False).ids
        reverse = dict(self.text.reverse); reverse.pop(ids[-1])
        with patch.object(self.text, 'reverse', reverse), self.assertRaises(KeyError):
            self.text.truncate('The person sighs. ' * 60 + ' book')

    def test_prompt_only_three_fields_no_target_token_instruction(self):
        messages = prompt.messages(row())
        content = messages[1]['content']
        raw = content.split('INPUT JSON\n', 1)[1].split('\n\nOUTPUT FORMAT', 1)[0]
        self.assertEqual(c.parse_json(raw), {k: row()[k] for k in ('question', 'choices', 'unstructured_cot')})
        self.assertNotIn('DO NOT USE', content)
        self.assertNotIn('60', messages[0]['content'])
        self.assertNotIn('target-model tokens', str(messages))
        self.assertIn(COT, c.parse_json(raw)['unstructured_cot'])

    def test_strict_json_stages_earlier_answer_kept_removed_sentence_informational(self):
        good = output()
        parsed = pilot.parse_result(json.dumps(good), COT)
        self.assertIn('correct answer', parsed['steps'][2]['text'])
        for bad in (dict(good, removed_final_sentence=None), dict(good, extra='answer'),
                    dict(good, steps=good['steps'][:2])):
            with self.assertRaises(ValueError): pilot.parse_result(json.dumps(bad), COT)
        with self.assertRaises(ValueError): pilot.parse_result('```json\n' + json.dumps(good) + '\n```', COT)
        no_removal = dict(good, removed_final_sentence='')
        self.assertEqual(pilot.parse_result(json.dumps(no_removal), COT)['removed_final_sentence'], '')

    def test_quote_punctuation_difference_and_step_overlap_do_not_trigger_retry(self):
        source = 'A beeping tone begins at 3.9s. Therefore, the correct answer is "3.9s."'
        good = output()
        for removed in ('Therefore, the correct answer is "3.9s".', source, 'Unmatched informational text'):
            value = dict(good, removed_final_sentence=removed)
            self.assertEqual(pilot.parse_result(json.dumps(value), source), value)
        same_step = dict(good, removed_final_sentence=good['steps'][2]['text'])
        self.assertEqual(pilot.parse_result(json.dumps(same_step), source), same_step)


class FakeGenerator:
    def __init__(self, *, interrupt=None, bad_first=False, always_bad=False, long=False):
        self.calls, self.interrupt = 0, interrupt
        self.bad_first, self.always_bad, self.long = bad_first, always_bad, long
        self.audit = dict(fixture=True, device='NO_GPU')

    def generate(self, messages):
        if self.interrupt is not None and self.calls == self.interrupt:
            raise RuntimeError('fixture interruption')
        self.calls += 1
        return dict(text=('invalid JSON' if self.always_bad or (self.bad_first and self.calls == 1)
                          else json.dumps(output(self.long))), stopped_at_eos=True,
                    generated_token_ids=[], input_tokens=123, output_tokens=100)


class PilotTests(Area):
    @classmethod
    def setUpClass(cls): cls.text = SamsoneText(TOKENIZER)

    def setUp(self):
        super().setUp()
        self.prepare()
        self.model = self.area / 'model'; fixture_model(self.model)
        self.args = parser().parse_args(['pilot', '--data-dir', str(self.data), '--audit-dir', str(self.folder),
                                         '--model-dir', str(self.model), '--tokenizer-dir', str(TOKENIZER),
                                         '--output-dir', str(self.area / 'pilot')])

    def run_pilot(self, generator):
        with redirect_stdout(io.StringIO()):
            return pilot.run(self.args, lambda: generator, READY, self.text)

    def test_twenty_complete_reuse_never_loads_model_and_long_steps_never_retry(self):
        gen = FakeGenerator(long=True)
        result = self.run_pilot(gen)
        self.assertEqual(result['status'], 'PILOT_PASS')
        self.assertEqual(gen.calls, 20)
        self.assertEqual(result['truncated_steps_by_stage']['audio_description_1'], 20)
        rows = [c.parse_json(s) for s in (self.args.output_dir / 'pilot_manifest.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(r['cot_steps'][1]['tokens'] == 60 for r in rows))
        self.assertTrue(all(r['original_metadata']['structured_cot'] == 'DO NOT USE THIS FIELD' for r in rows))
        with redirect_stdout(io.StringIO()):
            again = pilot.run(self.args, lambda: self.fail('completed run must not load a model'), READY, self.text)
        self.assertEqual(again, result)

    def test_invalid_json_repair_raw_attempts_saved(self):
        gen = FakeGenerator(bad_first=True)
        self.run_pilot(gen)
        self.assertEqual(gen.calls, 21)
        first = c.parse_json((self.args.output_dir / 'raw_generations.jsonl').read_text().splitlines()[0])
        self.assertEqual(len(first['attempts']), 2)
        self.assertEqual(first['attempts'][0]['generation']['text'], 'invalid JSON')
        self.assertIn('validation_error', first['attempts'][0])
        self.assertEqual(self.run_pilot(FakeGenerator())['status'], 'PILOT_PASS')

    def test_informational_removed_sentence_never_causes_generation_retry(self):
        class PunctuationGenerator(FakeGenerator):
            def generate(self, messages):
                result = super().generate(messages)
                value = c.parse_json(result['text'])
                value['removed_final_sentence'] = 'Therefore, the correct answer is "3.9s".'
                result['text'] = json.dumps(value)
                return result
        generator = PunctuationGenerator()
        report = self.run_pilot(generator)
        self.assertEqual(report['status'], 'PILOT_PASS')
        self.assertEqual(generator.calls, 20)
        self.assertEqual(report['generation_attempts'], 20)
        self.assertEqual(report['retried_rows'], 0)
        self.assertEqual(report['removed_final_sentence_policy'], pilot.REMOVED_SENTENCE_POLICY)

    def test_validation_failures_still_have_exactly_twenty_rows(self):
        gen = FakeGenerator(always_bad=True)
        report = self.run_pilot(gen)
        self.assertEqual(gen.calls, 40)
        self.assertEqual(report['status'], 'PILOT_FAILED')
        self.assertEqual(report['counts'], {'FAILED': 20})

    def test_seven_plus_thirteen_resume_partial_tail_backup(self):
        with self.assertRaisesRegex(RuntimeError, 'interruption'): self.run_pilot(FakeGenerator(interrupt=7))
        path = self.args.output_dir / 'raw_generations.jsonl'
        durable = path.read_bytes()
        with path.open('ab') as f: f.write(b'{"interrupted":')
        gen = FakeGenerator()
        report = self.run_pilot(gen)
        self.assertEqual(gen.calls, 13)
        self.assertTrue(path.read_bytes().startswith(durable))
        backups = list(path.parent.glob('raw_generations.jsonl.partial-*'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), b'{"interrupted":')
        self.assertEqual(report['status'], 'PILOT_PASS')
        self.assertTrue((path.parent / 'previous_failure.json').exists())
        self.assertFalse((path.parent / 'failure.json').exists())

    def test_changed_identity_progress_and_original_metadata_rejected(self):
        self.run_pilot(FakeGenerator())
        self.args.max_attempts = 3
        with self.assertRaisesRegex(ValueError, 'identity changed'): self.run_pilot(FakeGenerator())
        self.args.max_attempts = 2
        progress_path = self.args.output_dir / 'progress.json'
        original_progress = progress_path.read_bytes()
        progress = c.read_json(progress_path); progress['rows_completed'] = 21
        c.write_json(progress_path, progress)
        with self.assertRaisesRegex(ValueError, 'progress identity/count'): self.run_pilot(FakeGenerator())
        progress_path.write_bytes(original_progress)
        path = self.args.output_dir / 'raw_generations.jsonl'
        lines = path.read_text(encoding='utf-8').splitlines()
        record = c.unseal(c.parse_json(lines[0])); record['original_metadata']['question'] = 'tampered'
        lines[0] = json.dumps(c.seal(record)); path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'metadata differs'): self.run_pilot(FakeGenerator())

    def test_duplicate_and_corrupt_complete_journal_rows_refused(self):
        self.run_pilot(FakeGenerator())
        path = self.args.output_dir / 'raw_generations.jsonl'; raw = path.read_bytes()
        path.write_bytes(raw + raw.splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, 'duplicate'): self.run_pilot(FakeGenerator())
        path.write_bytes(raw.replace(b'question_analysis', b'question_analysiX', 1))
        with self.assertRaisesRegex(ValueError, 'checksum'): self.run_pilot(FakeGenerator())

    def test_bad_environment_before_any_generator_or_pilot_output(self):
        with patch.object(environment, 'check', return_value=dict(status='INCOMPATIBLE')):
            with self.assertRaisesRegex(RuntimeError, 'incompatible'):
                pilot.run(self.args, lambda: self.fail('must not load'))
        self.assertFalse(self.args.output_dir.exists())


class EnvironmentSubmitTests(Area):
    def setUp(self):
        super().setUp()
        self.model = self.area / 'model'; fixture_model(self.model)
        self.args = parser().parse_args(['submit', '--data-dir', str(self.data), '--audit-dir', str(self.folder),
                                         '--model-dir', str(self.model), '--output-dir', str(self.area / 'space dir/out'),
                                         '--report', str(self.area / 'submission.json')])

    def test_model_inventory_stat_only_and_missing_artifact_distinct(self):
        inv = environment.model_inventory(self.model)
        self.assertIn('fixture.safetensors', inv['weight_shard_stat'])
        with patch.object(environment.importlib, 'import_module', side_effect=AssertionError('no ML import')):
            result = environment.check(self.area / 'absent', TOKENIZER)
            self.assertEqual(result['failure_category'], 'artifact')
            result = environment.check(self.model, self.area / 'absent')
            self.assertEqual(result['failure_category'], 'artifact')

    def test_incompatible_import_diagnosed_without_installer(self):
        with patch.object(environment.importlib, 'import_module', side_effect=ImportError('fixture incompatible package')):
            result = environment.check(self.model, TOKENIZER)
        self.assertEqual(result['status'], 'INCOMPATIBLE')
        self.assertEqual(result['failure_category'], 'environment')
        self.assertFalse(result['packages_changed'])
        self.assertFalse(result['model_weights_loaded'])

    def test_single_gpu_both_queues_and_space_arguments(self):
        for queue in ('pdgpu-3090', 'pdgpu-5090'):
            self.args.queue = queue
            cmd = submit.command(self.args, 'fixture')
            self.assertEqual([cmd[cmd.index(k) + 1] for k in ('-p', '-g', '-c', '-m', '-n')], [queue, '1', '8', '32G', '1'])
            forwarded = shlex.split(cmd[-1])
            self.assertEqual(forwarded[forwarded.index('--output-dir') + 1], str(self.args.output_dir))

    def test_no_vc_when_source_env_failure_or_preflight_only(self):
        with patch.object(submit.subprocess, 'run', side_effect=AssertionError('must not submit')):
            result = submit.run(self.args)
            self.assertFalse(result['vc_attempted'])
            self.prepare()
            self.args.report = self.area / 'env_failure.json'
            with patch.object(environment, 'check', return_value=dict(status='INCOMPATIBLE')):
                self.assertFalse(submit.run(self.args)['vc_attempted'])
            self.args.report = self.area / 'preflight.json'; self.args.preflight_only = True
            with patch.object(environment, 'check', return_value=READY), patch.dict(os.environ, CONDA_PREFIX='/existing env'):
                self.assertEqual(submit.run(self.args)['status'], 'CPU_READY')

    def test_one_submission_forwards_selected_environment_path(self):
        self.prepare()
        with patch.object(environment, 'check', return_value=READY), patch.dict(os.environ, CONDA_PREFIX='/existing env', CUDA_VISIBLE_DEVICES=''), \
                patch.object(submit.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='fixture_job', stderr='')) as run:
            result = submit.run(self.args)
        self.assertEqual(result['status'], 'SUBMITTED')
        self.assertEqual(run.call_count, 1)
        self.assertEqual(shlex.split(run.call_args.args[0][-1])[:3], ['env', 'AUDIOMCQ_COT3_ENV=/existing env', 'bash'])
        self.assertNotIn('CUDA_VISIBLE_DEVICES', run.call_args.kwargs['env'])


class RuntimeInterfaceTests(unittest.TestCase):
    def fixtures(self):
        calls = {}
        class Tensor:
            shape = (1, 4)
            def to(self, device): calls['input_device'] = device; return self
        class Generated:
            def __getitem__(self, index):
                calls['slice'] = index
                return types.SimpleNamespace(tolist=lambda: [8, 9])
        class Model:
            def to(self, device): calls['model_device'] = device; return self
            def eval(self): return self
            def requires_grad_(self, value): calls['grad'] = value; return self
            def parameters(self): return [types.SimpleNamespace(dtype='BF16', numel=lambda: 2)]
            def generate(self, **kwargs): calls['generate'] = kwargs; return Generated()
        class Tokenizer:
            eos_token_id, pad_token_id = 9, 0
            def apply_chat_template(self, messages, **kwargs): calls['template'] = kwargs; return 'rendered'
            def __call__(self, text, **kwargs): calls['tokenize'] = kwargs; return {'input_ids': Tensor(), 'attention_mask': Tensor()}
            def decode(self, ids, **kwargs): return '{"fixture":true}'
        def load_model(*args, **kwargs): calls['load'] = kwargs; return Model()
        torch = types.SimpleNamespace(
            bfloat16='BF16', inference_mode=nullcontext, manual_seed=lambda seed: calls.update(seed=seed),
            version=types.SimpleNamespace(cuda='fixture'),
            backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
                                           cudnn=types.SimpleNamespace(allow_tf32=True)),
            cuda=types.SimpleNamespace(device_count=lambda: 1, is_bf16_supported=lambda: True,
                                       set_device=lambda n: None, manual_seed_all=lambda n: None,
                                       get_device_name=lambda n: 'INTERFACE_FIXTURE', synchronize=lambda: None,
                                       max_memory_allocated=lambda n: 123))
        tf = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer()),
                                   GenerationConfig=lambda **kwargs: types.SimpleNamespace(**kwargs),
                                   Qwen3_5ForConditionalGeneration=types.SimpleNamespace(from_pretrained=load_model))
        return calls, torch, tf

    def test_real_wrapper_calls_bf16_sdpa_greedy_non_thinking_cache(self):
        from audiomcq_cot3.runtime import QwenGenerator
        calls, torch, tf = self.fixtures()
        with patch.dict(sys.modules, torch=torch, transformers=tf):
            gen = QwenGenerator('/fixture')
            result = gen.generate(prompt.messages(row()))
            gen.max_input_tokens = 3
            with self.assertRaisesRegex(ValueError, 'source text is never truncated'): gen.generate([])
        self.assertEqual(calls['load']['torch_dtype'], 'BF16')
        self.assertEqual(calls['load']['attn_implementation'], 'sdpa')
        self.assertTrue(calls['load']['local_files_only'])
        self.assertFalse(calls['template']['enable_thinking'])
        cfg = calls['generate']['generation_config']
        self.assertEqual((cfg.do_sample, cfg.num_beams, cfg.use_cache, cfg.max_new_tokens), (False, 1, True, 1024))
        self.assertEqual(calls['model_device'], 'cuda:0')
        self.assertFalse(calls['grad'])
        self.assertTrue(result['stopped_at_eos'])
        self.assertEqual(calls['slice'], (0, slice(4, None)))

    def test_multi_gpu_or_no_bf16_refused_before_model_loading(self):
        from audiomcq_cot3.runtime import QwenGenerator
        for count, bf16 in ((0, True), (2, True), (1, False)):
            calls, torch, tf = self.fixtures()
            torch.cuda.device_count = lambda: count
            torch.cuda.is_bf16_supported = lambda: bf16
            with patch.dict(sys.modules, torch=torch, transformers=tf), self.assertRaises(RuntimeError): QwenGenerator('/fixture')
            self.assertNotIn('load', calls)


class BashTests(Area):
    def test_python310_and_all_bash_syntax(self):
        for path in [*c.PACKAGE.glob('*.py'), Path(__file__), ROOT / 'tests/validate_audiomcq_cot3.py']:
            ast.parse(path.read_text(encoding='utf-8'), feature_version=(3, 10))
        scripts = [*c.PACKAGE.glob('*.sh'), *[c.ROOT / name for name in (
            'audit_audiomcq_cot3.sh', 'run_audiomcq_cot3_pilot_3090.sh', 'run_audiomcq_cot3_pilot_5090.sh')]]
        self.assertEqual(len(scripts), 5)
        for path in scripts:
            self.assertNotIn(b'\r', path.read_bytes(), str(path))
            done = subprocess.run([str(BASH), '-n', str(path)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
        blocks = re.findall(r'```bash\n(.*?)```', (c.PACKAGE / 'README.md').read_text(encoding='utf-8'), re.S)
        self.assertEqual(len(blocks), 5)
        for block in blocks:
            done = subprocess.run([str(BASH), '-n'], input=block, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)

    def shell_fixture(self):
        base = self.area / 'conda base'
        profile = base / 'etc/profile.d/conda.sh'; profile.parent.mkdir(parents=True)
        profile.write_text('conda() {\nif [[ "$1" != activate ]]; then echo forbidden-conda-mutation >&2; return 90; fi\nexport CONDA_PREFIX="/fixture env/$2"\n}\n', encoding='utf-8')
        binary = self.area / 'bin'; binary.mkdir()
        fake = binary / 'python'
        fake.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$FIXTURE_CAPTURE"\nprintf "%s" "$CUDA_VISIBLE_DEVICES" > "$FIXTURE_CUDA"\n', encoding='utf-8')
        fake.chmod(0o755)
        env = dict(os.environ, RSMOL_CONDA_BASE=str(base), AUDIOMCQ_COT3_ENV='selected env',
                   FIXTURE_CAPTURE=str(self.area / 'args'), FIXTURE_CUDA=str(self.area / 'cuda'),
                   CUDA_VISIBLE_DEVICES='0', PATH=str(binary) + os.pathsep + os.environ['PATH'])
        return env

    def test_real_bash_entry_arguments_cpu_hidden_gpu_preserved(self):
        env = self.shell_fixture()
        for script, mode, hidden in ((c.ROOT / 'audit_audiomcq_cot3.sh', 'audit', True),
                                      (c.ROOT / 'run_audiomcq_cot3_pilot_3090.sh', 'submit', True),
                                      (c.ROOT / 'run_audiomcq_cot3_pilot_5090.sh', 'submit', True),
                                      (c.PACKAGE / 'run.sh', 'pilot', False)):
            args = [str(BASH), str(script)] + (['pilot'] if mode == 'pilot' else []) + ['--check-args', '--data-dir', '/data with spaces']
            done = subprocess.run(args, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            captured = (self.area / 'args').read_bytes().decode().split('\0')
            self.assertIn(mode, captured)
            self.assertIn('/data with spaces', captured)
            self.assertEqual((self.area / 'cuda').read_text(), '' if hidden else '0')

    def test_clone_existing_cpu_ready_performs_no_install_or_clone(self):
        env = self.shell_fixture()
        done = subprocess.run([str(BASH), str(c.PACKAGE / 'clone_env.sh'), '--report-dir', str(self.area / 'report')],
                              env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('No clone or installation was performed', done.stdout)
        self.assertNotIn('pip', (self.area / 'args').read_bytes().decode())

    def test_clone_protected_source_destination_refused(self):
        done = subprocess.run([str(BASH), str(c.PACKAGE / 'clone_env.sh'), '--destination', 'mellow_c8204d8'],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 2)
        self.assertIn('separate from existing training', done.stderr)

    def test_clone_adapts_only_new_env_with_torch_pinned_interface_fixture(self):
        env = self.shell_fixture()
        profile = Path(env['RSMOL_CONDA_BASE']) / 'etc/profile.d/conda.sh'
        profile.write_text('conda() {\nprintf "%s\\n" "$*" >> "$FIXTURE_CAPTURE"\n'
                           'if [[ "$1" == activate ]]; then export CONDA_PREFIX="/fixture env/$2"; fi\n}\n', encoding='utf-8')
        fake = self.area / 'bin/python'
        fake.write_text('''#!/usr/bin/env bash
printf "%s :: %s\\n" "$CONDA_PREFIX" "$*" >> "$FIXTURE_CAPTURE"
if [[ " $* " == *" audiomcq_cot3 env "* ]]; then
  report=''
  while [[ $# -gt 0 ]]; do
    if [[ "$1" == --report ]]; then report="$2"; break; fi
    shift
  done
  if [[ "$CONDA_PREFIX" == */mellow_c8204d8 ]]; then
    printf '{"status":"INCOMPATIBLE","failure_category":"environment"}' > "$report"
    exit 1
  fi
  printf '{"status":"CPU_READY"}' > "$report"
fi
if [[ " $* " == *" pip install "* && "$CONDA_PREFIX" != */audiomcq_qwen35_pilot ]]; then exit 95; fi
''', encoding='utf-8', newline='\n')
        done = subprocess.run([str(BASH), str(c.PACKAGE / 'clone_env.sh'), '--report-dir', str(self.area / 'report')],
                              env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        log = (self.area / 'args').read_text(encoding='utf-8')
        self.assertIn('create --yes --name audiomcq_qwen35_pilot --clone /fixture env/mellow_c8204d8', log)
        installs = [line for line in log.splitlines() if 'pip install' in line]
        self.assertEqual(len(installs), 1)
        self.assertTrue(installs[0].startswith('/fixture env/audiomcq_qwen35_pilot ::'))
        self.assertIn('--constraint', installs[0])
        self.assertIn('transformers==5.3.0', installs[0])


if __name__ == '__main__': unittest.main(verbosity=2)
