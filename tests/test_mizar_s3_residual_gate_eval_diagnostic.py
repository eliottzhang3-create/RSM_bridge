"""Epoch selection and observational MMAR20 diagnostics, using explicit CPU fixtures."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from mizar_s3_residual_gate_eval import arguments, benchmark, diagnostic, eval_audio, preflight, registry, runtime, submit
from test_mizar_s3_residual_gate_eval import synthetic
from test_mizar_s3_residual_gate_eval_tensors import native

ROOT = Path(__file__).resolve().parents[1]


def tokenizer():
    return types.SimpleNamespace(eos_token_id=0, all_special_ids=[0, 17],
        decode=lambda ids, **kw: '|'.join(map(str, ids)))


def prompt():
    return dict(input_ids=torch.tensor([[3, 4, 0]+[17]*253]),
                attention_mask=torch.tensor([[1, 1, 1]+[0]*253]))


class DiagnosticTests(unittest.TestCase):
    def test_epoch2132_all_six_and_diagnostics_all_three_exact_paths_resources(self):
        jobs = submit.planned(submit.parse_args(['all', '--step', '2132']))
        self.assertEqual(len(jobs), 6)
        for job in jobs:
            a = job['resolved']
            self.assertEqual(a.checkpoint, registry.targets(2132)[job['target']].resolve())
            self.assertEqual(a.expected_step, 2132)
            self.assertEqual(a.output_dir.name, 'model--step-2132')
            self.assertIn('v2', str(a.output_dir))
            self.assertEqual(a.runtime_config, a.checkpoint.parent.parent/'runtime.json')
        jobs = submit.planned(submit.parse_args(['all', '--diagnostics']))
        self.assertEqual(len(jobs), 3)
        for job in jobs:
            self.assertEqual(job['mode'], 'diagnostic')
            self.assertEqual(job['benchmark'], 'mmar')
            self.assertEqual(job['resolved'].expected_step, 4264)
            self.assertIn(registry.DIAGNOSTIC_NAMESPACE, str(job['resolved'].output_dir))
            cmd = submit.command(job, 'fixture')
            self.assertEqual([cmd[cmd.index(f)+1] for f in ('-p', '-c', '-m', '-g', '-n')],
                             ['pdgpu-4090', '8', '32G', '1', '1'])
            self.assertIn('diagnostic', cmd[-1])
        with contextlib.redirect_stderr(io.StringIO()):
            for argv in (['all', '--diagnostics', '--step', '2132'], ['all', 'mmau', '--diagnostics']):
                with self.assertRaises(SystemExit): submit.parse_args(argv)
            with self.assertRaises(SystemExit):
                arguments.parse_args(argv=['--benchmark', 'mmar', '--eval-variant', 'l11_14x3',
                    '--step', '4264', '--checkpoint', '/a/formal/checkpoints/model--step-2132.ckpt'])
        for step in (2132, 4264):
            a = submit.planned(submit.parse_args(['l17_20x3', 'mmar', '--output-root', '/out',
                '--checkpoint', f'/a/formal/checkpoints/model--step-{step}.ckpt']))[0]['resolved']
            self.assertEqual(a.output_dir.name, f'model--step-{step}')
            self.assertEqual(a.expected_step, step)

    def test_real_save_read_epoch2132_no_sha_and_cursor_mismatch_rejected_all_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            for target in registry.ROUTES:
                saved, config, contract = synthetic(target)
                saved.update(total_step=2132, epoch=1)
                self.assertEqual(contract.training_cursor(2132, contract.geometry(272796)), (1, 0))
                saved['contract'].pop('code_sha256', None)
                path = Path(temp)/target/'formal/checkpoints/model--step-2132.ckpt'
                path.parent.mkdir(parents=True)
                torch.save(saved, path)
                (path.parent.parent/'runtime.json').write_text(json.dumps(config))
                a = arguments.parse_args(argv=['--eval-variant', target, '--benchmark', 'mmar', '--checkpoint', str(path)])
                checked = preflight.check(a)
                self.assertEqual((checked['checkpoint_step'], checked['checkpoint_epoch']), (2132, 1))
                self.assertFalse(checked['training_sha_gate'])
                bad = copy.deepcopy(saved); bad['epoch'] = 2
                with self.assertRaises(ValueError): runtime.validate_checkpoint(bad, config, target, 2132)
                with self.assertRaises(ValueError): runtime.validate_checkpoint(saved, config, target, 4264)

    def test_statistics_even_median_empty_partition_and_signed_bias(self):
        self.assertEqual(diagnostic.describe([1, 3, 9, 7]), dict(count=4, mean=5, median=5, min=1, max=9))
        self.assertEqual(diagnostic.describe([]), dict(count=0, mean=None, median=None, min=None, max=None))
        p = prompt(); regions = diagnostic.region_positions(p['input_ids'][0].tolist(),
            p['attention_mask'][0].tolist(), 0, {0, 17})
        self.assertEqual([len(regions[k]) for k in ('audio', 'separator', 'question_text', 'prompt_special', 'prompt_padding', 'answer')],
                         [126, 1, 2, 1, 253, 0])
        bias = diagnostic.loop_bias_report(types.SimpleNamespace(loop_bias=torch.tensor([[-3., 4.], [0., 0.]])))
        self.assertEqual(bias['repeats'][0]['l2'], 5.)
        self.assertEqual(bias['repeats'][0]['mean_abs'], 3.5)
        self.assertAlmostEqual(bias['repeats'][0]['rms'], math.sqrt(12.5))
        self.assertEqual(bias['repeats'][1]['max_abs'], 0.)
        with self.assertRaises(ValueError): diagnostic.describe([float('nan')])

    def test_real_three_route_hooks_preserve_generation_and_final_causal_token_gates(self):
        for target in registry.ROUTES:
            for attention in ('eager', 'sdpa'):
                model, _ = native(target, attention); model.eval().requires_grad_(False)
                lm = model.caption_decoder.lm
                audit = runtime.install_forward_audit(lm, target, max_sequence_tokens=683)
                # Force a short known decode AFTER the real thirty-layer forward.
                def logits(module, inputs, kwargs, output):
                    length = kwargs['inputs_embeds'].shape[1]
                    output.logits.fill_(-10.)
                    output.logits[:, -1, {383: 5, 384: 6}.get(length, 0)] = 10.
                handle = lm.register_forward_hook(logits, with_kwargs=True)
                prefix = torch.randn(1, 383, 16)
                before = [len(g._forward_hooks) for g in lm.model.repeat_gates]
                with torch.inference_mode():
                    baseline = runtime.greedy_decode(model, tokenizer(), prefix, eval_variant=target, context={})
                    measured = diagnostic.diagnose_prefix(model, tokenizer(), prefix, prompt(), target)
                handle.remove()
                self.assertEqual(baseline['generated_token_ids'], measured['generated_token_ids'])
                self.assertEqual(measured['answer_token_ids_for_statistics'], [5, 6])
                self.assertEqual(measured['diagnostic_sequence_tokens'], 385)
                self.assertEqual(audit['checked_forwards'], 7)
                self.assertEqual(before, [len(g._forward_hooks) for g in lm.model.repeat_gates])
                for repeat in measured['repeats']:
                    self.assertEqual(repeat['causal_parity']['status'], 'PASS')
                    self.assertEqual(repeat['regions']['audio']['count'], 126)
                    self.assertEqual(repeat['regions']['question_text']['count'], 2)
                    self.assertEqual(repeat['regions']['answer']['count'], 2)
                    # Answer positions are counted once, including the final non-EOS token.
                    self.assertEqual(repeat['regions']['answer'], diagnostic.describe(repeat['gate_values'][383:]))

    def test_diagnostic_and_full_eval_use_identical_actual_inputs_and_encode_audio_once(self):
        for target in registry.ROUTES:
            model, _ = native(target); model.eval().requires_grad_(False)
            runtime.install_forward_audit(model.caption_decoder.lm, target, max_sequence_tokens=683)
            tok = tokenizer(); tok.encode = lambda *a, **kw: [3, 4, 0]; tok.pad_token_id = 17
            encoder = types.SimpleNamespace(tokenize=lambda *a: prompt())
            loaded = (model, tok, torch.device('cpu'), encoder, eval_audio, {'eval_variant': target}, {})
            sample = dict(prompt='Question? a) Yes b) No', waveform=torch.linspace(-1, 1, 24*32000))
            def eos(module, inputs, output):
                output.logits.fill_(-10.)
                output.logits[:, -1, 0] = 10.
            handle = model.caption_decoder.lm.register_forward_hook(eos)
            standard = benchmark.generate(loaded, sample)
            self.assertEqual(model.audio_encoder.calls, 1)
            measured = diagnostic.generate_diagnostic(loaded, sample)
            self.assertEqual(model.audio_encoder.calls, 2)
            handle.remove()
            for key in ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prompt_attention_mask',
                        'audio_half_sha256', 'input_fingerprint_sha256', 'prefix_shape'):
                self.assertEqual(standard[key], measured[key], key)

    def test_eos_empty_and_300_token_cap_final_position683(self):
        model, _ = native('l11_14x3'); model.eval().requires_grad_(False)
        runtime.install_forward_audit(model.caption_decoder.lm, 'l11_14x3', max_sequence_tokens=683)
        with torch.inference_mode():
            for ids in ([0], [5]*300):
                generated = dict(generated_token_ids=ids, generated_text='fixture', generated_text_raw='fixture',
                    generated_token_count=len(ids), max_new_tokens=300,
                    stop_reason='eos_token' if ids[-1] == 0 else 'max_new_tokens')
                with patch.object(runtime, 'greedy_decode', return_value=generated):
                    measured = diagnostic.diagnose_prefix(model, tokenizer(), torch.randn(1, 383, 16), prompt(), 'l11_14x3')
                for repeat in measured['repeats']:
                    count = 0 if ids == [0] else 300
                    self.assertEqual(repeat['regions']['answer']['count'], count)
                    self.assertEqual(len(repeat['gate_values']), 383+count)
                    if count == 0: self.assertIsNone(repeat['regions']['answer']['mean'])

    def test_three_diagnostic_submission_control_flow(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp)/'submission.json'
            with patch.object(preflight, 'check', return_value={'status': 'READY_FOR_GPU'}) as check, \
                 patch.object(submit.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout='mock', stderr='')) as vc:
                self.assertEqual(submit.main(['all', '--diagnostics', '--submission-report', str(path)]), 0)
                self.assertEqual((check.call_count, vc.call_count), (3, 3))
                self.assertTrue(all(j['mode'] == 'diagnostic' for j in json.loads(path.read_text())['jobs']))

    def test_first20_metadata_order_resume_and_summary_with_explicit_inference_fixture(self):
        records = [dict(id=str(999-i), question='Question?', choices=['Yes', 'No'], answer='Yes', audio_path='x.wav')
                   for i in range(1000)]
        for target in registry.ROUTES:
            with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()), patch.object(os, 'fsync'):
                root = Path(temp); audio = root/'audio'; audio.mkdir(); (audio/'x.wav').write_bytes(b'fixture')
                a = arguments.parse_args('diagnostic', ['--eval-variant', target, '--benchmark', 'mmar',
                    '--checkpoint', str(root/'formal/checkpoints/model--step-4264.ckpt'), '--audio-root', str(audio),
                    '--metadata-json', str(root/'meta.json')])
                loaded = (types.SimpleNamespace(caption_decoder=types.SimpleNamespace(lm=types.SimpleNamespace(
                    model=types.SimpleNamespace(loop_bias=torch.zeros(2, 576))))), None, None, None, None, {'fixture': True}, {})
                regions = diagnostic.region_positions(prompt()['input_ids'][0].tolist(), prompt()['attention_mask'][0].tolist(), 1, {0, 17})
                def generate(loaded, sample):
                    values = [0.25]*384
                    return dict(generated_text='Yes', generated_token_ids=[5, 0], region_positions=regions,
                        repeats=[dict(repeat=r, gate_values=values, causal_parity={'status': 'PASS'},
                            regions={k: diagnostic.describe(values[p] for p in v) for k, v in regions.items()}) for r in (2, 3)])
                with patch.object(diagnostic.benchmark.mmar, 'load_mmar_records', return_value=records), \
                     patch.object(runtime, 'read_checkpoint'), patch.object(runtime, 'sha256_file', return_value='fixture'), \
                     patch.object(runtime, 'evaluation_sources', return_value={}), patch.object(runtime, 'load_runtime', return_value=loaded), \
                     patch.object(diagnostic, 'generate_diagnostic', side_effect=[generate(None, None)]*7+[RuntimeError('interrupt')]):
                    with self.assertRaises(RuntimeError): diagnostic.run(a)
                with patch.object(diagnostic.benchmark.mmar, 'load_mmar_records', return_value=records), \
                     patch.object(runtime, 'read_checkpoint'), patch.object(runtime, 'sha256_file', return_value='fixture'), \
                     patch.object(runtime, 'evaluation_sources', return_value={}), patch.object(runtime, 'load_runtime', return_value=loaded), \
                     patch.object(diagnostic, 'generate_diagnostic', side_effect=generate) as inference:
                    report = diagnostic.run(a)
                    self.assertEqual(report['status'], 'PASS')
                    self.assertEqual(inference.call_count, 13)
                    rows = [json.loads(line) for line in (a.output_dir/'samples.jsonl').read_text().splitlines()]
                    self.assertEqual([r['id'] for r in rows], [r['id'] for r in records[:20]])
                    summary = json.loads((a.output_dir/'gate_summary.json').read_text())
                    self.assertEqual(summary['gate_summary'][0]['pooled_tokens']['count'], 126*20)
                    self.assertEqual(summary['gate_summary'][0]['per_question_means']['count'], 20)
                    for name in ('gate_summary.csv', 'per_sample_gates.csv', 'loop_bias.json', 'loop_bias.csv'):
                        self.assertTrue((a.output_dir/name).is_file())
                    raw = a.output_dir/'samples.jsonl'
                    raw.write_bytes(raw.read_bytes()+b'bad complete line\n')
                    with self.assertRaises(ValueError): diagnostic.run(a)

    def test_real_bash_both_task_entrypoints(self):
        bash = 'C:/Program Files/Git/bin/bash.exe' if sys.platform == 'win32' else '/bin/bash'
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)/'conda base'; profile = base/'etc/profile.d/conda.sh'; profile.parent.mkdir(parents=True)
            profile.write_text('conda() { return 0; }\npython() { "'+Path(sys.executable).as_posix()+'" "$@"; }\n')
            env = {**os.environ, 'RSMOL_CONDA_BASE': base.as_posix()}
            for entry, extra, count in (
                ('run_mizar_s3_residual_gate_eval_4090.sh', ['--step', '2132'], 6),
                ('run_mizar_s3_residual_gate_diagnostics_4090.sh', [], 3)):
                result = subprocess.run([bash, str(ROOT/'code/RSmol'/entry), 'all', *extra, '--check-args'],
                    env=env, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [json.loads(line) for line in result.stdout.splitlines()]
                self.assertEqual(len(rows), count)
                self.assertTrue(all(r['binding']['expected_step'] == (2132 if count == 6 else 4264) for r in rows))


if __name__ == '__main__': unittest.main()
