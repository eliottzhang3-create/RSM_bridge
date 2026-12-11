"""Phase-one real native32 numerics, native tokens, sampling, reports and durability."""
import contextlib
import copy
import io as streamio
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone.models.multimodal import AudioLM
from samsone.models.projectors import NonLinearProjector
from samsone.data.preprocessing.audio import ToMono, CropOrPad
from samsone356m_s2_option_logitnorm_calibration import (admission, analyze, arguments,
    contract, inputs, io, recurrent, released_state, runtime, statistics, storage, submit, worker)

ROOT = Path(__file__).resolve().parents[1]
TEMP = ROOT/'.cache/option_logitnorm_calibration_tests'
TEMP.mkdir(parents=True, exist_ok=True)


def row(index=0, choices=None, gold=0):
    choices = choices or ['car', 'rain', 'voice', 'music']
    question = 'What is HEARD?'
    return dict(sample_key=f'sample_{index}', id=f'id_{index}', source='audiomcq',
        source_dataset='AudioCaps', source_sample_key=f'original_{index}', filepath1='original.wav', filepath2='',
        question=question, choices=choices, gold_option_index=gold, gold_letter='abcd'[gold],
        gold_choice=choices[gold], answer=f'{"abcd"[gold]}) {choices[gold]}',
        input=question+' '+' '.join(f'{c}) {v}' for c, v in zip('abcd', choices)),
        option_valid_mask_abcd=[True]*4, schema_version='s2ac_a2_direct_identity_preserved_train_v1',
        prompt_contract='alignkd_direct_mcq_v1', target_format='lowercase_letter_rparen_gold_option_text',
        audio_identity='sha256-f32le-32000:'+'0'*64, formal_exact20_audio_hash='sha256-f32le-32000:'+'0'*64)


def tokens():
    tokenizer = AutoTokenizer.from_pretrained(contract.DEFAULT_TEXT, local_files_only=True)
    tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})
    mapping = io.read(common.PACKAGE/'prune_map.json')
    return tokenizer, {int(v): int(k) for k, v in mapping.items()}


class Text(torch.nn.Module):
    def __init__(self, tokenizer, backend='sdpa'):
        super().__init__()
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=32,
            vocab_size=34111, num_attention_heads=2, num_key_value_heads=1,
            tie_word_embeddings=True, bos_token_id=0, eos_token_id=0, pad_token_id=0, use_cache=True)
        cfg._attn_implementation = backend
        self.model = LlamaForCausalLM(cfg).float()
        self.embedding_layer = self.model.get_input_embeddings()
        self.tokenizer = tokenizer

    def get_embeddings_from_tokens(self, ids):
        return self.embedding_layer(ids)


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.weight = torch.nn.Parameter(torch.ones(384))

    def forward(self, features):
        x = features['input_features']*self.weight
        return x, torch.ones(x.shape[:2], device=x.device)


class Features:
    def __call__(self, waveform, mask):
        # Explicit small encoder/features fixture, not a production Whisper measurement.
        return {'input_features': waveform.mean().expand(1, 50, 384).clone()+.1}


def instance(backend='sdpa', loop=True):
    tokenizer, mapping = tokens()
    torch.manual_seed(1234)
    model = AudioLM(Encoder(), NonLinearProjector(384, 16), Text(tokenizer, backend))
    if loop:
        model.text_model.model.config.use_cache = False
        recurrent.install(model.text_model.model)
    model.eval().requires_grad_(False)
    return SimpleNamespace(model=model, device=torch.device('cpu'), dtype=torch.float32,
        _original_to_pruned_token_id=mapping, to_mono=ToMono(), crop_or_pad=CropOrPad(480000),
        feature_extractor=Features())


def manifest_fixture(folder, count=1003):
    from samsone_s2_data_prepare.prepare import mapping_entry
    root = folder/'dataset'; root.mkdir()
    audio = root/'original.wav'; audio.write_bytes(b'explicit_path_stat_fixture_not_decoded')
    stamp = dict(bytes=audio.stat().st_size, mtime_ns=audio.stat().st_mtime_ns)
    rows = [row(i) for i in range(count)]
    io.write(root/'train.json', rows)
    io.write(root/'audio_path_map.json', {r['sample_key']: mapping_entry(r, str(audio)) for r in rows})
    (root/'audio_audit.jsonl').write_text(json.dumps(dict(resolved_path=str(audio), stat=stamp))+'\n', encoding='utf-8')
    io.write(root/'dataset_report.json', dict(kept_by_source={'AudioCaps': count}))
    files = {p.name: dict(bytes=p.stat().st_size, sha256=io.file_sha(p)) for p in root.iterdir()}
    seal = dict(rows=count, seal_sha256='EXPLICIT_SEALED_METADATA_FIXTURE', files=files)
    io.write(root/'manifest.json', seal)
    obj = SimpleNamespace(model=SimpleNamespace(text_model=SimpleNamespace(tokenizer=tokens()[0])),
                          _original_to_pruned_token_id=tokens()[1])
    a = SimpleNamespace(data_dir=root)
    with patch('samsone_s2_data_prepare.prepare.verify_dataset', return_value=seal), contextlib.redirect_stdout(streamio.StringIO()):
        manifest = inputs.prepare(a, obj)
    return manifest


def audit(controls=False):
    checks = {'independent_control_fixture': dict(finite=True, full_top1_equal=True, label_top1_equal=True)} if controls else {}
    return dict(shared_blocks=49, coda_blocks=21, total_formal_blocks=70, gate_after=[25, 37, 49],
        final_norm_calls=3, head_calls=3, extra_control_blocks=56 if controls else 0,
        controls=checks, scientific_status='READY', numeric_control_policy='diagnostic_only_no_thresholds')


def binding_fixture(manifest):
    return dict(protocol=contract.protocol(), manifest_sha256=manifest['seal_sha256'],
        model={'checkpoint_sha256': 'EXPLICIT_PRODUCTION_CHECKPOINT_FIXTURE'}, source_sha256=contract.source_identity())


class FakeEngine:
    def __init__(self, fail_after=None):
        self.calls = 0; self.prefixes = 0; self.fail_after = fail_after

    def prefix(self, record):
        self.prefixes += 1; return record

    def extract(self, value, record, controls=False):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise RuntimeError('explicit interruption fixture')
        self.calls += 1
        z = np.full((3, contract.VOCAB), -24, dtype=np.float32)
        for t in range(3):
            z[t, record['candidate_token_ids']] = np.array([2, 1, -1, -2], dtype=np.float32)*(t+1)
        return z, audit(controls)


def finish(folder, manifest, binding, result):
    report = dict(result, status='PASS', state_unchanged=True, experiment_sha256=io.digest(binding))
    io.write(folder/'worker_report.json', report)
    keys = ('rows', 'exits', 'experiment_sha256', 'questions_sha256', 'progress_sha256', 'artifact_inventory_sha256')
    io.write(folder/'raw_complete.json', dict(status='PASS', **{k: report[k] for k in keys}))


class NativeTests(unittest.TestCase):
    def test_construct_persistable_native_audit_with_path_arguments(self):
        from samsone356m_s2_option_logitnorm_calibration import initialization
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            folder = Path(tmp)
            checkpoint = folder/'released-fixture.ckpt'
            checkpoint.write_bytes(b'explicit_constructor_stat_fixture')
            a = SimpleNamespace(checkpoint=checkpoint, text_model_dir=folder/'text',
                                whisper_dir=folder/'whisper')
            native = instance(loop=False)
            # Native construction itself is covered separately by the strict-loader
            # and frontend tests; retain its actual Path-valued audit interface.
            native_audit = dict(text_model_dir=a.text_model_dir, whisper_dir=a.whisper_dir,
                                checkpoint_sha256=io.file_sha(checkpoint), tokenizer={},
                                whisper_config={}, feature_extractor_config={})
            with patch.object(initialization, 'construct', return_value=(native, native_audit)):
                engine, audit = runtime.construct(a)
            engine.verify()
            self.assertEqual(audit['text_model_dir'], str(a.text_model_dir))
            self.assertEqual(audit['whisper_dir'], str(a.whisper_dir))
            self.assertEqual(audit['text_config']['id2label'], {'0': 'LABEL_0', '1': 'LABEL_1'})
            # These are the complete objects the coordinator and worker persist.
            io.write(folder/'admission.json', dict(status='READY_FOR_GPU', model_audit=audit))
            io.write(folder/'model_audit.json', audit)
            self.assertEqual(io.read(folder/'model_audit.json'), audit)
            self.assertEqual(io.read(folder/'admission.json')['model_audit'], audit)

    def test_native_BPE_first_letter_complete_answer_and_original_prefix(self):
        from samsone356m_s2_l14_25x3_concat_gate import data as original
        tokenizer, mapping = tokens()
        for r in (row(), row(choices=['CAR', 'car', 'voice', 'music'], gold=1),
                  row(choices=['café', 'rain', 'voice', 'music'])):
            got = inputs.encode(r, tokenizer, mapping)
            old = original.encode_record(r, original.text_dataset(tokenizer))
            start = old['response'].index(1)
            self.assertEqual(got['prompt_ids'], old['post'][:start])
            self.assertEqual(got['original_answer_ids'], old['post'][start:])
            self.assertEqual(got['first_letter_token_id'], mapping[tokenizer.encode(r['gold_letter'])[0]])
        self.assertEqual(inputs.encode(row(choices=['CAR', 'car', 'voice', 'music']), tokenizer, mapping)['gold_slots'], [0, 1])
        with self.assertRaises(ValueError):
            inputs.encode(dict(row(), option_valid_mask_abcd=[True, False, True, True]), tokenizer, mapping)

    def test_real70blocks_three_postgate_native_codas_and_parameter_identity(self):
        from transformers.models.llama.modeling_llama import LlamaModel
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder as Original
        for backend in ('eager', 'sdpa'):
            obj = instance(backend)
            engine = runtime.Runtime(obj)
            r = inputs.encode(row(), obj.model.text_model.tokenizer, obj._original_to_pruned_token_id)
            value = dict(inputs_embeds=torch.randn(1, r['readout']+1, 16),
                         attention_mask=torch.ones(1, r['readout']+1, dtype=torch.long))
            initial = runtime.state_digest(obj.model)
            blocks, norms, heads, gates = [], [], [], []
            handles = [engine.decoder.norm.register_forward_hook(lambda *_: norms.append(1)),
                engine.lm.lm_head.register_forward_hook(lambda *_: heads.append(1)),
                engine.decoder.shared_gate.register_forward_hook(lambda _m, args, out: gates.append((args[0].clone(), out.clone())))]
            for i, layer in enumerate(engine.decoder.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=i: blocks.append(i)))
            z, got = engine.extract(value, r)
            for h in handles: h.remove()
            self.assertEqual((len(blocks), len(norms), len(heads), len(gates)), (70, 3, 3, 3))
            self.assertEqual(blocks, list(contract.SCHEDULE[:49])+list(range(25, 32))*3)
            reference = copy.copy(engine.decoder); reference.__class__ = Original
            anchors = []
            hook = reference.shared_gate.register_forward_hook(lambda _m, _v, out: anchors.append(out.clone()))
            with torch.inference_mode():
                native = engine.lm.lm_head(reference(**value, use_cache=False).last_hidden_state[:, -1])[0]
            hook.remove()
            tail = copy.copy(engine.decoder); tail.__class__ = LlamaModel; tail._modules = dict(engine.decoder._modules)
            tail.layers = torch.nn.ModuleList(list(engine.decoder.layers)[25:])
            tail.config = copy.deepcopy(engine.decoder.config); tail.config.num_hidden_layers = 7
            with torch.inference_mode():
                for i, anchor in enumerate(anchors):
                    want = engine.lm.lm_head(tail(inputs_embeds=anchor, attention_mask=value['attention_mask'], use_cache=False).last_hidden_state[:, -1])[0]
                    np.testing.assert_allclose(z[i], want.numpy(), rtol=2e-5, atol=2e-6)
                wrong = engine.lm.lm_head(tail(inputs_embeds=gates[0][0], attention_mask=value['attention_mask'], use_cache=False).last_hidden_state[:, -1])[0]
            self.assertGreater(float((wrong-torch.from_numpy(z[0])).abs().max()), 1e-4)
            np.testing.assert_allclose(z[2], native.numpy(), rtol=2e-5, atol=2e-6)
            again, checked = engine.extract(value, dict(r, gold_slots=[3]), controls=True)
            np.testing.assert_array_equal(z, again)
            self.assertEqual(checked['scientific_status'], 'READY')
            self.assertEqual(initial, runtime.state_digest(obj.model))
            self.assertTrue(all(p.grad is None for p in obj.model.parameters()))
            with patch.object(engine.decoder.layers[20], 'forward', side_effect=RuntimeError('injected')):
                with self.assertRaises(RuntimeError): engine.extract(value, r)
            engine.extract(value, r)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
            with torch.no_grad(): engine.decoder.shared_gate.linear.bias.add_(1)
            with self.assertRaisesRegex(ValueError, 'freshly initialized'): engine.verify()

    def test_actual_released_state_load_and_project_training_rejection(self):
        obj = instance(loop=False)
        saved = {'state_dict': {'audio_lm.'+n: v.bfloat16() for n, v in obj.model.state_dict().items()}}
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            path = Path(tmp)/'released.ckpt'; torch.save(saved, path)
            released_state.load_checkpoint(obj.model, path)
            for n, v in obj.model.state_dict().items():
                self.assertTrue(torch.equal(v, saved['state_dict']['audio_lm.'+n].float()))
            for field in ('route', 'contract', 'schema_version', 'optimizer_inventory'):
                torch.save(dict(saved, **{field: 'project_training'}), path)
                with self.assertRaisesRegex(ValueError, 'original released'): released_state.load_checkpoint(obj.model, path)
            broken = copy.deepcopy(saved); broken['state_dict'].pop('audio_lm.sep_token')
            torch.save(broken, path)
            with self.assertRaisesRegex(ValueError, 'keys differ'): released_state.load_checkpoint(obj.model, path)

    def test_WAV_native_front_once_and_GT_blindness(self):
        import soundfile
        obj = instance(); engine = runtime.Runtime(obj)
        r = inputs.encode(row(), obj.model.text_model.tokenizer, obj._original_to_pruned_token_id)
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            path = Path(tmp)/'stereo.wav'
            soundfile.write(path, np.stack([np.sin(np.arange(4000)/31), np.cos(np.arange(4000)/27)], axis=1), 8000)
            r.update(audio_path=str(path), audio_stat=dict(bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns))
            calls = []
            hook = obj.model.audio_encoder.register_forward_hook(lambda *_: calls.append(1))
            value = engine.prefix(r); z, _ = engine.extract(value, r)
            hook.remove(); self.assertEqual(len(calls), 1)
            again, _ = engine.extract(value, dict(r, gold_slots=[3], original_answer_ids=[1, 0]))
            np.testing.assert_array_equal(z, again)
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in obj.model.parameters()))


class Mathematics(unittest.TestCase):
    def test_centering_projection_full_vocab_gold_set_and_no_epsilon(self):
        r = dict(candidate_token_ids=[2, None, 4, 8], gold_slots=[0, 2])
        z = np.full(contract.VOCAB, -15., dtype=np.float32); z[[2,4,8]] = [3., 1., -1.]
        got = statistics.actual(z, r)
        self.assertAlmostEqual(got['nll_full'], got['nll_conditional']-got['log_label_mass'])
        out = statistics.reconstruct(z, r, 5.)
        selected = [2,4,8]; mask = np.ones(contract.VOCAB, dtype=bool); mask[selected] = False
        np.testing.assert_array_equal(out[mask], z[mask])
        self.assertAlmostEqual(float(out[selected].mean()), float(z[selected].mean()))
        self.assertAlmostEqual(float(np.linalg.norm(out[selected]-out[selected].mean())), 5.)
        scaled = z.astype(float); scaled[selected] = 1+7*(z[selected]-1)
        np.testing.assert_allclose(out, statistics.reconstruct(scaled, r, 5.), atol=1e-12)
        zero = z.copy(); zero[selected] = 2.
        np.testing.assert_array_equal(statistics.reconstruct(zero, r, 5.), zero)
        at_threshold = z.astype(float); at_threshold[selected] = [0., 0., 0.]
        np.testing.assert_array_equal(statistics.reconstruct(at_threshold, r, 5.), at_threshold)
        extreme = z.copy(); extreme[selected] = [-1e5, -2e5, -3e5]; extreme[9] = 3e5
        self.assertTrue(math.isfinite(statistics.actual(extreme, r)['nll_full']))
        stats, candidates = statistics.candidate_radii([1., 2., 3., 20.])
        self.assertEqual(stats['median'], 2.5); self.assertFalse(candidates[-1]['within_user_bounds'])
        self.assertTrue(all(not c['selected'] for c in candidates))
        self.assertEqual(statistics.candidate_radii([0.]*1000)[1], [])

    def test_fixed_sampling_and_explicit_future_decoupled_loss_contract(self):
        a = inputs.sample_indices(272824); b = inputs.sample_indices(272824)
        self.assertEqual(a, b); self.assertEqual(len(set(a)), 1000); self.assertNotEqual(a, sorted(a))
        with self.assertRaises(ValueError): inputs.sample_indices(999)
        p = contract.protocol()
        self.assertEqual(p['future_loss']['letter_weights'], [.07, .29, .64])
        self.assertEqual(p['future_loss']['text_beta'], 1.)
        self.assertFalse(p['training_implemented']); self.assertFalse(p['future_loss']['denominator_detach'])


class Pipeline(unittest.TestCase):
    def test_real1000_native_inputs_sampling_no_audio_read_and_seal_rejection(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            manifest = manifest_fixture(Path(tmp))
            self.assertEqual(len(manifest['records']), 1000)
            inputs.verify_sources(manifest)
            bad = copy.deepcopy(manifest); bad['records'][0]['prompt_ids'].append(1)
            with self.assertRaises(ValueError): inputs.verify(bad)
            bad = copy.deepcopy(manifest); bad['selected_source_indices'].reverse()
            bad = io.sealed({k:v for k,v in bad.items() if k!='seal_sha256'})
            with self.assertRaises(ValueError): inputs.verify(bad)

    def test_full1000_durable_interruption_recovery_reports_and_fresh_CPU_analysis(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            root = Path(tmp); manifest = manifest_fixture(root)
            folder = root/'result'; folder.mkdir(); binding = binding_fixture(manifest)
            io.claim(folder, binding); io.write(folder/'input_manifest.json', manifest)
            a = SimpleNamespace(output_dir=folder)
            with contextlib.redirect_stdout(streamio.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'interruption'):
                    worker.run_samples(a, FakeEngine(fail_after=13), manifest, binding)
            with (folder/'questions.jsonl').open('ab') as f: f.write(b'{"unfinished":')
            with (folder/'progress.jsonl').open('ab') as f: f.write(b'{"unfinished":')
            with contextlib.redirect_stdout(streamio.StringIO()):
                engine = FakeEngine(); result = worker.run_samples(a, engine, manifest, binding)
                finish(folder, manifest, binding, result)
                empty = FakeEngine(); repeated = worker.run_samples(a, empty, manifest, binding)
            self.assertEqual((result['new_questions'], result['reused_questions']), (987, 13))
            self.assertEqual((empty.calls, empty.prefixes, repeated['new_questions']), (0, 0, 0))
            self.assertTrue(list(folder.glob('questions.jsonl.partial-*.bin')))
            self.assertTrue(list(folder.glob('progress.jsonl.partial-*.bin')))
            summary = analyze.analyze(folder)
            self.assertEqual(summary['stage'], 'AWAITING_USER_RADIUS')
            self.assertIsNone(summary['selected_radius']); self.assertIsNone(summary['selected_tau'])
            self.assertEqual(summary['T1_centered_norm']['n'], 1000)
            self.assertAlmostEqual(summary['T1_centered_norm']['median'], math.sqrt(10))
            self.assertFalse(summary['automatic_training'])
            self.assertEqual(len(summary['radius_candidates']), 4)
            # Make original audio unavailable; a fresh analysis must not import ML/audio packages.
            manifest_audio = Path(manifest['records'][0]['audio_path']); manifest_audio.rename(manifest_audio.with_suffix('.not_available'))
            script = ('import sys,builtins; sys.path.insert(0,sys.argv[1]); original=builtins.__import__; '
                'exec("def guarded(name,*a,**kw):\\n if name.split(\'.\')[0] in (\'torch\',\'transformers\',\'torchaudio\',\'soundfile\'):'
                '\\n  raise AssertionError(\'ML/audio import forbidden\')\\n return original(name,*a,**kw)"); '
                'builtins.__import__=guarded; from samsone356m_s2_option_logitnorm_calibration.analyze import analyze; '
                'r=analyze(sys.argv[2]); assert r["samples"]==1000; print("FRESH_CPU_ANALYSIS_PASS")')
            done = subprocess.run([sys.executable, '-B', '-c', script, str(contract.ROOT), str(folder)],
                capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': os.pathsep.join(sys.path)})
            self.assertEqual(done.returncode, 0, done.stderr); self.assertIn('FRESH_CPU_ANALYSIS_PASS', done.stdout)
            path = folder/'logits/0000.npz'; raw = path.read_bytes(); path.write_bytes(raw+b'tampered')
            with self.assertRaisesRegex(ValueError, 'checksum'): storage.Journal(folder, manifest['records'], io.digest(binding))

    def test_orphan_artifact_progress_repair_and_wrong_identity_refusal(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            root = Path(tmp); manifest = manifest_fixture(root)
            folder = root/'result'; folder.mkdir(); binding = binding_fixture(manifest); experiment=io.digest(binding)
            engine = FakeEngine(); r = manifest['records'][0]; z, a = engine.extract(None, r, True)
            storage.save_artifact(folder, r, experiment, z)
            journal = storage.Journal(folder, manifest['records'], experiment)
            journal.append(r, z, {name:statistics.actual(z[t],r) for t,name in enumerate(contract.EXITS)}, a)
            self.assertTrue(journal.rows[0]['artifact']['orphan']['exact'])
            (folder/'progress.jsonl').write_bytes(b'')
            fixed = storage.Journal(folder, manifest['records'], experiment)
            self.assertEqual(len(io.lines(fixed.progress)), 1)
            with self.assertRaises(ValueError): storage.Journal(folder, manifest['records'], 'wrong_experiment')
            io.append(fixed.progress, dict(row_index=1))
            with self.assertRaisesRegex(ValueError, 'progress'): storage.Journal(folder, manifest['records'], experiment)

    def test_submit_resources_failure_zero_vc_and_JSON_config_keys(self):
        a = arguments.parse(['--checkpoint', 'source with spaces.ckpt', '--output-dir', 'out with spaces'])
        cmd = submit.command(a, Path('config with spaces.json'), 'tag')
        for key, value in (('-p','pdgpu-4090'),('-g','1'),('-c','8'),('-m','32G'),('-n','1')):
            self.assertEqual(cmd[cmd.index(key)+1], value)
        compute = shlex.split(cmd[-1]); self.assertEqual(compute[-1], 'config with spaces.json')
        self.assertEqual(io.stable({'id2label': {0:'a'}}), {'id2label': {'0':'a'}})
        with self.assertRaises(ValueError): io.stable({'x': {0:1, '0':2}})
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            with patch.object(contract, 'ROOT', Path(tmp)), patch.object(admission, 'check', side_effect=RuntimeError('CPU failed')), patch.object(submit.subprocess, 'run') as vc:
                with contextlib.redirect_stdout(streamio.StringIO()): rc = submit.main(['--output-dir', str(Path(tmp)/'output')])
                self.assertEqual(rc, 1); vc.assert_not_called()
        self.assertEqual(worker.device_binding({'CUDA_VISIBLE_DEVICES':'GPU-one'}), 'GPU-one')
        for env in ({'CUDA_VISIBLE_DEVICES':'0,1'}, {'WORLD_SIZE':'8'}, {'CUDA_VISIBLE_DEVICES':''}):
            with self.assertRaises(ValueError): worker.device_binding(env)

    def test_actual_Bash_preview_without_conda_or_ML(self):
        bash = 'C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
        wrappers = [contract.ROOT/f'run_samsone356m_option_logitnorm_calibration_{gpu}.sh'
                    for gpu in ('4090', '3090')]
        env = {**os.environ, 'SAMSONE_PREVIEW_PYTHON': sys.executable.replace('\\','/'), 'RSMOL_CONDA_BASE':'NO_SUCH_CONDA'}
        for wrapper in wrappers:
            done = subprocess.run([bash, str(wrapper), '--check-args', '--output-dir', 'output with spaces'], env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            preview = json.loads(done.stdout); self.assertEqual(preview['protocol']['samples'], 1000)
            for key, value in (('-p','pdgpu-4090'),('-g','1'),('-c','8'),('-m','32G'),('-n','1')):
                self.assertEqual(preview['vc_args'][preview['vc_args'].index(key)+1], value)
            self.assertTrue(preview['arguments']['output_dir'].endswith('output with spaces'))
            self.assertFalse(preview['protocol']['training_implemented'])
        for source in (*wrappers, contract.PACKAGE/'run.sh'):
            syntax = subprocess.run([bash, '-n', str(source)], capture_output=True, text=True)
            self.assertEqual(syntax.returncode, 0, syntax.stderr)

    def test_fresh_worker_binds_before_torch_and_uses_original_owner(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            root=Path(tmp); manifest=manifest_fixture(root); folder=root/'output'; folder.mkdir()
            binding=binding_fixture(manifest)
            io.claim(folder,binding); io.write(folder/'input_manifest.json',manifest)
            config=io.sealed(dict(arguments={k:str(folder if k=='output_dir' else root/k) for k in
                ('checkpoint','data_dir','text_model_dir','whisper_dir','output_dir')},
                binding=binding,input_manifest=manifest,phase=1))
            path=root/'config.json'; io.write(path,config)
            script=ROOT/'tests/samsone356m_option_logitnorm_calibration_cpu_worker.py'
            done=subprocess.run([sys.executable,'-B',str(script),str(path)],capture_output=True,text=True,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'GPU-startup-fixture'})
            self.assertEqual(done.returncode,0,done.stderr+done.stdout)
            self.assertTrue((folder/'fixture_bound_before_torch').exists())
            report=io.read(folder/'worker_report.json')
            self.assertEqual(report['status'],'PASS'); self.assertEqual(report['gpu_uuid'],'EXPLICIT_GPU_STARTUP_FIXTURE')

    def test_successful_submission_and_preflight_only_handoff(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as tmp:
            root=Path(tmp); ready=dict(status='READY_FOR_GPU',binding={'fixture':True})
            with patch.object(contract,'ROOT',root), patch.object(admission,'check',return_value=(ready,{'fixture':True})), \
                 patch.object(submit.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout='SUBMITTED',stderr='')) as vc:
                with contextlib.redirect_stdout(streamio.StringIO()):
                    self.assertEqual(submit.main(['--preflight-only','--output-dir',str(root/'output')]),0)
                vc.assert_not_called()
                with contextlib.redirect_stdout(streamio.StringIO()):
                    self.assertEqual(submit.main(['--output-dir',str(root/'output')]),0)
                self.assertEqual(vc.call_count,1)
                submitted=vc.call_args.args[0]; self.assertEqual(submitted[:2],['vc','submit'])
                self.assertEqual(submitted[submitted.index('-p')+1],'pdgpu-4090')
                self.assertEqual(submitted[submitted.index('-g')+1],'1')
                configs=list((root/'log/samsone356m_option_logitnorm_calibration').glob('*.config.json'))
                self.assertEqual(len(configs),2)
                self.assertTrue(all(io.verify_seal(io.read(p))['phase']==1 for p in configs))


if __name__ == '__main__':
    unittest.main()
