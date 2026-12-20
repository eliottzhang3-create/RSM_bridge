"""Stdlib-only real files/journals with explicit synthetic generation/API fixtures."""
from collections import Counter
import contextlib
import copy
import io as streams
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch
import urllib.error
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from sdeval_judge import admission, cli, common as io, config as c, engine, protocol, transport
from samsone_speech_sdeval_generation import config as gen, storage as gs


def api_response(score=7, model='gpt-4o-2024-11-20', text=None):
    return dict(id='explicit_mock_response', model=model, system_fingerprint='fp_mock',
        choices=[dict(finish_reason='stop', message=dict(role='assistant', content=text or f'Explanation. Rating: [[{score}]]'))],
        usage=dict(prompt_tokens=12, completion_tokens=8, total_tokens=20))


def send_ok(_url, payload, key, _timeout):
    assert key == 'fixture-not-a-real-key'
    assert 'max_tokens' not in payload and 'max_completion_tokens' not in payload
    return dict(status='http_ok', http_status=200, body=api_response(), retryable=False)


class Case(unittest.TestCase):
    def setUp(self):
        self.folder = ROOT/'audit_reports/.sdeval_judge_test_tmp'/uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        path = self.folder.resolve()
        assert path.is_relative_to((ROOT/'audit_reports/.sdeval_judge_test_tmp').resolve())
        shutil.rmtree(path)

    def fixture(self, empty=True):
        a = c.parse(['check', 'all', '--generation-root', str(self.folder/'generations'),
            '--prepared-dir', str(self.folder/'prepared'), '--output-root', str(self.folder/'judgments'),
            '--min-interval', '0'])
        sources = ['RAVDESS']*80+['JL-Corpus']*384+['MEAD']*825
        meta = [dict(utt_id=f'id{i}', transcript=f'Statement {i} café', info='sad', wav_path=f'{s}/id{i}.wav',
            dataset_name=s, target=[dict(reply='REFERENCE_SECRET_NOT_SENT')]*5) for i, s in enumerate(sources)]
        inputs = [dict(row_index=i, utt_id=m['utt_id'], source=sources[i], transcript=m['transcript'], info=m['info'],
            target=m['target'], metadata_record_sha256=io.sha(m), prepared_audio=dict(storage='prepared_root', path=f'audio/{i}.wav',
            bytes=123, sha256='c'*64)) for i, m in enumerate(meta)]
        io.write(a.prepared_dir/'provenance/test-emo.json', meta)
        self.metadata_sha = io.identity(a.prepared_dir/'provenance/test-emo.json')['sha256']
        (a.prepared_dir/'inputs.jsonl').write_bytes(b''.join(io.canonical(r)+b'\n' for r in inputs))
        manifest = dict(format=1, status='AUDIO_READY', rows=c.ROWS, counts=c.COUNTS,
            binding=dict(metadata_sha256=self.metadata_sha), inputs_sha256=io.identity(a.prepared_dir/'inputs.jsonl')['sha256'])
        manifest['seal_sha256'] = io.sha(manifest); self.seal = manifest['seal_sha256']
        io.write(a.prepared_dir/'manifest.json', manifest)
        for name, spec in c.MODELS.items():
            folder = c.generation_dir(a, name); folder.mkdir(parents=True)
            checkpoint = dict(bytes=456, sha256=('a' if name == 'cot' else 'b')*64)
            config = dict(format=1, model=name, checkpoint=checkpoint, base_checkpoint_sha256='d'*64,
                source=dict(generation_fixture='recorded_sha'), protocol=gen.PROTOCOL,
                dataset=dict(manifest_seal_sha256=self.seal, metadata_sha256=self.metadata_sha,
                    inputs_sha256=manifest['inputs_sha256'], rows=c.ROWS, counts=c.COUNTS))
            io.write(folder/'run_config.json', config)
            audit = dict(checkpoint_sha256=checkpoint['sha256'], checkpoint_bytes=456, base_checkpoint_sha256='d'*64,
                logical_layers=32 if name == 'cot' else 47, use_cache=False, max_new_tokens=965,
                final_restore=dict(status='FINAL_MODEL_CONTRACT_PASS', schema_version=spec['schema'], route=spec['route'],
                    step=3879, cursor=[3, 0], strict_load=True, loaded_values_exact=True, tied_weights=True,
                    named_inventory_verified=True, stage1_checkpoint_loaded=False, optimizer_created=False))
            io.write(folder/'model_audit.json', audit)
            io.write(folder/'progress.json', dict(status='GENERATION_PASS', completed=c.ROWS, total=c.ROWS))
            records = []; predictions = {}
            for i, m in enumerate(meta):
                bad = empty and name == 'token_gate' and i == 17
                text = '<think>THINK_SECRET_NOT_SENT</think><answer>Useful reply</answer>' if not bad else '<think>x</think><answer>unfinished'
                tokens = [1]*965 if bad else [1, 0]
                row = dict(row_index=i, utt_id=m['utt_id'], source=sources[i], prepared_audio=inputs[i]['prepared_audio'],
                    generated_text=text, generated_token_ids=tokens, generated_original_token_ids=tokens,
                    stop_reason='max_new_tokens' if bad else 'eos_token', checked_forwards=len(tokens),
                    audio_encoder_calls=1, projector_calls=1, prefix_tokens=59, generation_seconds=.01,
                    first_sample_check=dict(status='PASS'), input_fingerprints=dict(waveform=f'fixture{i}', features=f'feature{i}', prompt=[3]*7),
                    **gs.parse_reply(text))
                predictions[m['utt_id']] = row['reply']; records.append(row)
            raw = []
            for row in records:
                item = dict(binding_sha256=io.sha(config), row=row); item['checksum'] = io.sha(item)
                raw.append(io.canonical(item)+b'\n')
            (folder/'raw_generations.jsonl').write_bytes(b''.join(raw))
            io.write(folder/'predictions_for_judge.json', predictions)
            report = dict(status='GENERATION_PASS', rows=c.ROWS, skipped=0, counts=c.COUNTS,
                binding_sha256=io.sha(config), model_checkpoint_sha256=checkpoint['sha256'],
                predictions_sha256=io.identity(folder/'predictions_for_judge.json')['sha256'],
                raw_generations_sha256=io.identity(folder/'raw_generations.jsonl')['sha256'],
                answer_status=dict(Counter(r['answer_status'] for r in records)),
                stop_reasons=dict(Counter(r['stop_reason'] for r in records)),
                full_format_valid=sum(r['full_format_valid'] for r in records),
                generated_tokens=sum(len(r['generated_token_ids']) for r in records))
            io.write(folder/'generation_report.json', report)
        for attr, value in [('SEAL', self.seal), ('METADATA_SHA', self.metadata_sha)]:
            p = patch.object(c, attr, value); p.start(); self.addCleanup(p.stop)
        return a

    def admitted(self):
        a = self.fixture()
        return a, admission.prepare(a), protocol.specification()


class Official(Case):
    def test_payload_exact_official_prompt_title_whitespace_and_no_reference_or_think(self):
        official = runpy.run_path(str(protocol.OFFICIAL/'prompts.py'))
        spec = protocol.specification(); strings, _ = protocol.load()
        self.assertEqual(strings['emotion_sys'], official['emotion_sys'])
        self.assertEqual(strings['emotion_user_input'], official['emotion_user_input'])
        for reply in ['', 'Useful reply', 'Unicode café']:
            row = dict(transcript='Hello', info='SADNESS', reply=reply, target='REFERENCE_SECRET', reasoning='THINK_SECRET')
            payload = protocol.payload(row, spec)
            expected = dict(model='gpt-4o', seed=1337, temperature=0, stream=False,
                messages=[dict(role='system', content=official['prompts']['test-emo']['sys']),
                    dict(role='user', content=official['prompts']['test-emo']['user_input'].format(statement='Hello', info='Sadness', response=reply))])
            self.assertEqual(payload, expected)
            self.assertNotIn('SECRET', json.dumps(payload))

    def test_official_parser_formats_and_no_silent_model_or_invalid_score_acceptance(self):
        spec = protocol.specification()
        for text, score in [('Rating: [[10]]', 10), ('Rating: [[6.5]]', 6.5), ('Rating: [8]', 8)]:
            self.assertEqual(protocol.response(api_response(text=text), spec)['score'], score)
        for text in ['no rating', 'Rating: [[11]]', 'Rating: [[0]]', 'Rating: [[-1]]', '']:
            value = api_response(); value['choices'][0]['message']['content'] = text
            with self.assertRaises(ValueError): protocol.response(value, spec)
        for field in ['model', 'finish', 'refusal', 'choices', 'content']:
            value = api_response()
            if field == 'model': value['model'] = 'other-model'
            elif field == 'finish': value['choices'][0]['finish_reason'] = 'length'
            elif field == 'refusal': value['choices'][0]['message']['refusal'] = 'refused'
            elif field == 'choices': value['choices'] = []
            else: value['choices'][0]['message']['content'] = None
            with self.assertRaises(ValueError): protocol.response(value, spec)


class Admission(Case):
    def test_full_both_generation_records_counts_and_one_empty_are_read_only(self):
        a = self.fixture()
        paths = [p for p in self.folder.rglob('*') if p.is_file()]
        before = {str(p): io.identity(p) for p in paths}
        result = admission.prepare(a)
        self.assertEqual(result['cot']['empty_replies'], 0); self.assertEqual(result['token_gate']['empty_replies'], 1)
        self.assertEqual(result['token_gate']['rows'][17]['reply'], '')
        self.assertEqual(before, {str(p): io.identity(p) for p in paths})
        self.assertFalse(a.output_root.exists())
        self.assertFalse((a.prepared_dir/'audio').exists())

    def test_changed_prediction_report_and_generation_partial_tail_rejected_before_api(self):
        for kind in ['prediction', 'report', 'tail', 'model', 'metadata']:
            # Restore individual bytes after each rejected mutation.
            a = self.fixture() if kind == 'prediction' else a
            folder = c.generation_dir(a, 'cot')
            path = folder/({'prediction': 'predictions_for_judge.json', 'report': 'generation_report.json',
                'tail': 'raw_generations.jsonl', 'model': 'model_audit.json'}.get(kind, 'progress.json'))
            if kind == 'metadata': path = a.prepared_dir/'provenance/test-emo.json'
            before = path.read_bytes()
            try:
                if kind == 'tail': path.write_bytes(before[:-1])
                else:
                    value = io.decode(before)
                    if kind == 'prediction': value['id0'] = 'changed'
                    elif kind == 'report': value['rows'] -= 1
                    elif kind == 'model': value['final_restore']['schema_version'] = 999
                    else: value[0]['info'] = 'changed'
                    io.write(path, value)
                with patch.object(transport, 'request', side_effect=AssertionError('must not call API')):
                    with self.assertRaises(ValueError): admission.prepare(a)
            finally:
                path.write_bytes(before)

    def test_cross_model_fingerprint_and_raw_checksum_changes_rejected(self):
        a = self.fixture(); folder = c.generation_dir(a, 'token_gate')
        path = folder/'raw_generations.jsonl'; before = path.read_bytes()
        values = [io.decode(line) for line in before.splitlines()]
        values[0]['row']['input_fingerprints']['waveform'] = 'changed'
        values[0]['checksum'] = io.sha({k: v for k, v in values[0].items() if k != 'checksum'})
        path.write_bytes(b''.join(io.canonical(v)+b'\n' for v in values))
        report = io.read(folder/'generation_report.json'); report['raw_generations_sha256'] = io.identity(path)['sha256']
        io.write(folder/'generation_report.json', report)
        with self.assertRaisesRegex(ValueError, 'cross-model'): admission.prepare(a)


class Http(Case):
    def test_non_json_reply_is_retained_and_never_treated_as_score(self):
        key = 'fixture-not-a-real-key'
        response = streams.BytesIO(('not json '+key).encode())
        response.status = 200; response.headers = {}
        opener = unittest.mock.Mock(); opener.open.return_value = response
        with patch.object(transport.urllib.request, 'build_opener', return_value=opener):
            result = transport.request('https://relay.invalid/v1', {}, key, 1)
        self.assertEqual(result['status'], 'invalid_response'); self.assertFalse(result['retryable'])
        self.assertIn('not json', result['raw_body']); self.assertNotIn(key, json.dumps(result))

    def test_urllib_post_json_bearer_timeout_no_redirect_and_no_sdk(self):
        response = streams.BytesIO(io.canonical(api_response()))
        response.status = 200; response.headers = {'x-request-id': 'fixture-request'}
        opener = unittest.mock.Mock(); opener.open.return_value = response
        payload = protocol.payload(dict(transcript='hi', info='sad', reply=''), protocol.specification())
        with patch.object(transport.urllib.request, 'build_opener', return_value=opener) as build:
            result = transport.request('https://relay.invalid/v1', payload, 'fixture-not-a-real-key', 13)
        req = opener.open.call_args.args[0]
        self.assertEqual(req.full_url, 'https://relay.invalid/v1/chat/completions')
        self.assertEqual(req.get_header('Authorization'), 'Bearer fixture-not-a-real-key')
        self.assertEqual(req.get_method(), 'POST'); self.assertEqual(io.decode(req.data), payload)
        self.assertEqual(opener.open.call_args.kwargs['timeout'], 13)
        self.assertIsInstance(build.call_args.args[0], transport.NoRedirect)
        self.assertEqual(result['status'], 'http_ok')
        self.assertIsNone(transport.NoRedirect().redirect_request(req, None, 302, '', {}, 'https://other.invalid'))

    def test_http_retryable_fatal_network_and_secret_redaction(self):
        key = 'fixture-not-a-real-key'
        for status, retry in [(429, True), (503, True), (400, False), (401, False), (302, False)]:
            error = urllib.error.HTTPError('https://relay.invalid', status, 'fixture', {'Retry-After': '3'}, streams.BytesIO(('error '+key).encode()))
            opener = unittest.mock.Mock(); opener.open.side_effect = error
            with patch.object(transport.urllib.request, 'build_opener', return_value=opener):
                result = transport.request('https://relay.invalid/v1', {}, key, 1)
            self.assertEqual(result['retryable'], retry); self.assertNotIn(key, json.dumps(result))
        opener.open.side_effect = urllib.error.URLError('connection '+key)
        with patch.object(transport.urllib.request, 'build_opener', return_value=opener):
            result = transport.request('https://relay.invalid/v1', {}, key, 1)
        self.assertEqual(result['status'], 'network_error'); self.assertTrue(result['charge_uncertain'])
        self.assertNotIn(key, json.dumps(result))


class Lifecycle(Case):
    def test_retry_budget_exhaustion_persists_three_attempts_and_stops(self):
        a, admissions, spec = self.admitted(); a.mode = 'pilot'
        send = unittest.mock.Mock(return_value=dict(status='network_error', retryable=True, charge_uncertain=True, error='timeout fixture'))
        with contextlib.redirect_stdout(streams.StringIO()):
            result = engine.execute(a, admissions['cot'], spec, 'fixture-not-a-real-key', send=send, sleep=lambda _: None)
        self.assertEqual(send.call_count, 3); self.assertEqual(result['api_attempts'], 3)
        self.assertEqual(result['scored_rows'], 0); self.assertEqual(result['status'], 'JUDGE_INCOMPLETE')

    def test_incomplete_summary_rejected_and_input_change_cannot_publish_pass(self):
        a, admissions, spec = self.admitted(); a.mode = 'pilot'; admitted = admissions['cot']
        with contextlib.redirect_stdout(streams.StringIO()):
            engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send_ok, sleep=lambda _: None)
        with self.assertRaises((ValueError, FileNotFoundError)):
            engine.summarize(a, admissions, spec)
        # Alter a bound input only after a response to exercise end-of-run guard.
        a.retry_failed = True
        other = admissions['token_gate']
        def changed(url, payload, key, timeout):
            path = c.generation_dir(a, 'token_gate')/'predictions_for_judge.json'
            path.write_bytes(path.read_bytes()+b' ')
            return send_ok(url, payload, key, timeout)
        with contextlib.redirect_stdout(streams.StringIO()), self.assertRaisesRegex(ValueError, 'changed during judging'):
            engine.execute(a, other, spec, 'fixture-not-a-real-key', send=changed, sleep=lambda _: None)
        report = io.read(c.output_dir(a, 'token_gate')/'evaluation_report.json')
        self.assertEqual(report['status'], 'JUDGE_INCOMPLETE'); self.assertIsNone(report['sd_eval_score'])

    def test_auth_failure_and_response_model_change_stop_without_fallback(self):
        a, admissions, spec = self.admitted(); a.mode = 'pilot'
        for name, result in [('cot', dict(status='http_fatal', http_status=401, error='HTTP401', retryable=False)),
                ('token_gate', dict(status='http_ok', http_status=200, body=api_response(model='different-model'), retryable=False))]:
            send = unittest.mock.Mock(return_value=result)
            with contextlib.redirect_stdout(streams.StringIO()):
                report = engine.execute(a, admissions[name], spec, 'fixture-not-a-real-key', send=send, sleep=lambda _: None)
            send.assert_called_once(); self.assertEqual(report['status'], 'JUDGE_INCOMPLETE')
            self.assertEqual(report['scored_rows'], 0); self.assertIsNone(report['sd_eval_score'])

    def test_both_pilot_reused_full2578_empty_scored_completed_zero_calls_and_summary(self):
        a, admissions, spec = self.admitted(); calls = []; sleeps = []
        def send(url, payload, key, timeout):
            calls.append(payload)
            self.assertNotIn('SECRET', json.dumps(payload))
            return send_ok(url, payload, key, timeout)
        a.mode = 'pilot'
        with contextlib.redirect_stdout(streams.StringIO()):
            for admitted in admissions.values():
                report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send, sleep=sleeps.append)
                self.assertEqual(report['status'], 'PILOT_PASS'); self.assertEqual(report['scored_rows'], 3)
                self.assertIsNone(report['sd_eval_score'])
            self.assertEqual(len(calls), 6)
            a.mode = 'judge'
            for admitted in admissions.values():
                report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send, sleep=sleeps.append)
                self.assertEqual(report['status'], 'SD_EVAL_JUDGE_PASS'); self.assertEqual(report['scored_rows'], 1289)
                self.assertEqual(report['sd_eval_score'], 7.); self.assertEqual(report['reused_selected_rows'], 3)
                self.assertEqual(report['empty_replies_scored'], 1 if admitted['model'] == 'token_gate' else 0)
            self.assertEqual(len(calls), 2578)
            for admitted in admissions.values():
                report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=lambda *_: self.fail('completed must not call API'))
                self.assertEqual(report['newly_scored_selected_rows'], 0)
        summary = engine.summarize(a, admissions, spec)
        self.assertEqual(summary['token_gate_minus_cot'], 0.)
        self.assertEqual(len((a.output_root/'paired_scores.csv').read_text(encoding='utf-8').splitlines()), 1290)
        self.assertEqual(sum('Response]\n\n' in p['messages'][1]['content'] for p in calls), 1)

    def test_transient_retry_records_both_attempts_and_no_automatic_malformed_rescore(self):
        a, admissions, spec = self.admitted(); a.mode = 'pilot'; admitted = admissions['cot']
        results = [dict(status='http_retryable', http_status=429, retryable=True, retry_after=4, error='HTTP429'),
                   send_ok('', {}, 'fixture-not-a-real-key', 1),
                   dict(status='http_ok', http_status=200, body=api_response(text='No valid score'), retryable=False)]
        with contextlib.redirect_stdout(streams.StringIO()):
            sleep = unittest.mock.Mock(); send = unittest.mock.Mock(side_effect=results)
            report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send, sleep=sleep)
            self.assertEqual(send.call_count, 3); self.assertEqual(report['scored_rows'], 1)
            self.assertIsNone(report['sd_eval_score']); self.assertEqual(report['status'], 'JUDGE_INCOMPLETE')
            self.assertEqual(sleep.call_args_list[0].args, (4,))
            report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=lambda *_: self.fail('no implicit rescore'))
            self.assertEqual(report['scored_rows'], 1)
            a.retry_failed = True
            report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send_ok, sleep=lambda _: None)
            self.assertEqual(report['status'], 'PILOT_PASS'); self.assertEqual(report['reused_selected_rows'], 1)

    def test_ambiguous_interruption_persisted_needs_explicit_retry_and_partial_tail_backup(self):
        a, admissions, spec = self.admitted(); a.mode = 'pilot'; admitted = admissions['cot']
        with contextlib.redirect_stdout(streams.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
            folder = c.output_dir(a, 'cot'); journal = folder/'request_journal.jsonl'
            with journal.open('ab') as f: f.write(b'{partial')
            report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=lambda *_: self.fail('ambiguous request must not resend'))
            self.assertEqual(report['interrupted_ambiguous_requests'], 1)
            self.assertEqual(len(list(folder.glob('*.bak'))), 1)
            a.retry_failed = True
            report = engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send_ok, sleep=lambda _: None)
            self.assertEqual(report['status'], 'PILOT_PASS')
            self.assertEqual(report['api_attempts'], 4)

    def test_binding_changes_and_corrupt_complete_journal_rejected(self):
        a, admissions, spec = self.admitted(); a.mode = 'pilot'; admitted = admissions['cot']
        with contextlib.redirect_stdout(streams.StringIO()):
            engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=send_ok, sleep=lambda _: None)
            changed = copy.deepcopy(spec); changed['seed'] = 9
            with self.assertRaises(ValueError): engine.execute(a, admitted, changed, 'fixture-not-a-real-key', send=lambda *_: self.fail())
            journal = c.output_dir(a, 'cot')/'request_journal.jsonl'
            with journal.open('ab') as f: f.write(b'{}\n')
            with self.assertRaises(ValueError): engine.execute(a, admitted, spec, 'fixture-not-a-real-key', send=lambda *_: self.fail())


class Interface(Case):
    def test_all_admissions_finish_before_any_paid_request(self):
        a = self.fixture()
        broken = c.generation_dir(a, 'token_gate')/'generation_report.json'
        broken.unlink()
        argv = ['pilot', 'all', '--generation-root', str(a.generation_root), '--prepared-dir', str(a.prepared_dir), '--output-root', str(a.output_root)]
        with patch.object(transport, 'request', side_effect=AssertionError('no API with one incomplete model')), \
             patch.dict(os.environ, {'SD_EVAL_API_KEY': 'fixture-not-a-real-key'}), contextlib.redirect_stdout(streams.StringIO()):
            self.assertEqual(cli.main(argv), 2)
        self.assertFalse(a.output_root.exists())

    def test_check_args_works_isolated_without_site_packages_inputs_key_or_network(self):
        path = ROOT/'code/RSmol/judge_sdeval_test_emo.py'
        result = subprocess.run([sys.executable, '-I', '-S', '-B', '-c',
            'import runpy,sys; sys.path.insert(0,sys.argv[1]); sys.argv=sys.argv[2:]; runpy.run_path(sys.argv[0],run_name="__main__")',
            str(path.parent), str(path), 'pilot', 'all', '--check-args'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        value = json.loads(result.stdout); self.assertFalse(value['sdk_required']); self.assertTrue(value['cpu_only'])
        self.assertFalse(value['network_used']); self.assertTrue(value['mode_would_call_api'])
        self.assertNotIn('SD_EVAL_API_KEY', value['args'])

    def test_check_no_api_or_output_and_missing_key_stops_before_request(self):
        a = self.fixture()
        argv = ['check', 'all', '--generation-root', str(a.generation_root), '--prepared-dir', str(a.prepared_dir), '--output-root', str(a.output_root), '--min-interval', '0']
        with patch.object(transport, 'request', side_effect=AssertionError('must not send')), \
             patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(streams.StringIO()):
            self.assertEqual(cli.main(argv), 0); self.assertFalse(a.output_root.exists())
            self.assertEqual(cli.main(['pilot', *argv[1:]]), 2); self.assertFalse(a.output_root.exists())
        self.assertFalse(any(n in sys.modules for n in ['torch', 'transformers', 'soundfile', 'openai']))

    def test_bad_endpoints_and_limits_rejected(self):
        for endpoint in ['http://relay.invalid', 'https://user:key@relay.invalid/v1', 'https://relay.invalid/v1?key=x', 'https://relay.invalid/v1#x']:
            with contextlib.redirect_stderr(streams.StringIO()), self.assertRaises(SystemExit): c.parse(['--base-url', endpoint])
        for option, value in [('--timeout', '0'), ('--max-attempts', '0'), ('--min-interval', '-1')]:
            with contextlib.redirect_stderr(streams.StringIO()), self.assertRaises(SystemExit): c.parse([option, value])


if __name__ == '__main__':
    unittest.main()
