"""Real small FP32 native32/token-gate47 math; explicit IO/production fixtures."""
import contextlib
import copy
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import torch
from transformers import LlamaConfig, LlamaForCausalLM, WhisperConfig, AutoTokenizer
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone.models.multimodal import AudioLM
from samsone.models.projectors import NonLinearProjector
from samsone.models.text.lm import HuggingFaceLM
from samsone_speech_sdeval_generation import config as c, model, generation as g, data, storage, submit, preflight, worker

ROOT = Path(__file__).resolve().parents[1]


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.folder = ROOT/'audit_reports/.sdeval_generation_test_tmp'/uuid.uuid4().hex
        self.folder.mkdir(parents=True)
        def cleanup():
            target = self.folder.resolve()
            if not target.is_relative_to((ROOT/'audit_reports/.sdeval_generation_test_tmp').resolve()):
                raise ValueError('invalid cleanup path')
            shutil.rmtree(target)
        self.addCleanup(cleanup)


def tiny(which, backend='sdpa', real_audio=False):
    torch.manual_seed(1234)
    lm = LlamaForCausalLM(LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=32,
        num_attention_heads=2, num_key_value_heads=1, vocab_size=32, bos_token_id=0, eos_token_id=0,
        pad_token_id=0, use_cache=False, tie_word_embeddings=True, max_position_embeddings=8192,
        rope_theta=100000, rms_norm_eps=1e-5)).float().eval()
    lm.set_attn_implementation(backend)
    if which == 'token_gate':
        from samsone356m_speech_stage2_l14_28x2_token_gate.recurrent import install
        core = install(lm)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            core.shared_gate.linear.weight.normal_(0, .03); core.shared_gate.linear.bias.fill_(-.7)
    text = HuggingFaceLM.__new__(HuggingFaceLM); torch.nn.Module.__init__(text)
    text.model = lm; text.embedding_layer = lm.get_input_embeddings(); text.tokens_map = {i: i for i in range(32)}
    class Tokenizer:
        def __call__(self, strings, **kw):
            width = 0 if strings[0] == '' else 7
            return dict(input_ids=torch.full((1, width), 3, dtype=torch.long), attention_mask=torch.ones(1, width, dtype=torch.long))
        def decode(self, ids, skip_special_tokens=False):
            return ''.join(('' if skip_special_tokens else '<eos>') if i == 0 else 'x' for i in ids)
    text.tokenizer = Tokenizer()
    class Encoder(torch.nn.Module):
        def forward(self, features):
            value = features['input_features']
            return value, torch.ones(value.shape[:2])
    encoder = Encoder()
    if real_audio:
        # Four real Whisper blocks, small width/positions; native parameter names.
        cfg = WhisperConfig(d_model=16, encoder_layers=4, encoder_attention_heads=2, encoder_ffn_dim=32,
            num_mel_bins=80, max_source_positions=50, dropout=0., attention_dropout=0., activation_dropout=0.)
        cfg._attn_implementation = backend
        encoder.encoder = torch.nn.Module(); encoder.encoder.encoder = WhisperEncoder(cfg)
    native = AudioLM(encoder, NonLinearProjector(384, 16), text).float().eval().requires_grad_(False)
    return SimpleNamespace(model=native, device=torch.device('cpu'), dtype=torch.float32, _sdeval_model=which)


def saved_payload(which):
    obj = tiny(which, real_audio=True)
    training, impl = model.modules(which)
    wrapped = torch.nn.Module(); wrapped.audio_lm = obj.model
    for name, p in wrapped.named_parameters():
        p.requires_grad_(impl.trainable_name(name))
    groups = impl.optimizer_groups(wrapped)
    opt = torch.optim.AdamW(groups, lr=.001)
    # Real FP32 updates of every trainable tensor, not simulated loaded values.
    for name, p in wrapped.named_parameters():
        if p.requires_grad: p.grad = torch.full_like(p, .0001)
    opt.step(); opt.zero_grad(set_to_none=True)
    geometry = training.geometry(165395)
    training.set_optimizer_lrs(opt, c.STEP, geometry)
    contract = dict(recipe=copy.deepcopy(training.RECIPE), geometry=geometry,
        initialization=dict(bytes=111, sha256='b'*64), base_initialization=dict(bytes=222, sha256=c.PUBLISHED_SHA),
        code='explicit_tiny_fixture', index_seal='recorded_not_reopened')
    cp = importlib.import_module(c.MODELS[which]['package']+'.checkpoint')
    # Actual producer schema, with explicitly synthetic final-step metadata.
    saved = cp.payload(wrapped, opt, contract, c.STEP, [], impl.frozen_digest(wrapped))
    saved['state_dict'] = {n: v.detach().clone() for n, v in saved['state_dict'].items()}
    return obj, saved


def fixture_row(index, source='MEAD'):
    text = '<think>I hear emotion.</think><answer>I am here for you.</answer>'
    return dict(row_index=index, utt_id=f'id{index}', source=source, generated_token_ids=[0],
        generated_original_token_ids=[0], generated_text=text, generated_text_with_special_tokens=text+'<eos>',
        stop_reason='eos_token', eos_generated=True, budget_exhausted=False, checked_forwards=1,
        audio_encoder_calls=1, projector_calls=1, prefix_tokens=59, generation_seconds=.01,
        input_fingerprints=dict(waveform='explicit_fixture', features='explicit_fixture', prompt_token_ids=[3]*7),
        first_sample_check=dict(status='PASS'), **storage.parse_reply(text))


class Restore(Case):
    def test_construct_full_final_override_uses_release_only_and_freezes_eval(self):
        for which in c.MODELS:
            trained, saved = saved_payload(which)
            release = self.folder/(which+'.release'); release.write_bytes(b'explicit released construction fixture')
            release_id = c.identity(release)
            saved['contract']['base_initialization'] = release_id
            training, _ = model.modules(which)
            saved['contract_sha256'] = training.digest(saved['contract'])
            checkpoint = self.folder/(which+'.final.ckpt'); torch.save(saved, checkpoint)
            args = c.jobs(c.parse([which]))[0]
            args.checkpoint, args.base_checkpoint = checkpoint, release
            original_import = importlib.import_module
            calls = []
            def native_construct(a, **kw):
                self.assertIsInstance(a.text_model_dir, str)
                self.assertIsInstance(a.whisper_dir, str)
                calls.append(a.checkpoint)
                return tiny('cot', real_audio=True), dict(checkpoint_sha256=release_id['sha256'])
            def fake_import(name):
                if name == c.MODELS[which]['package']+'.initialization':
                    return SimpleNamespace(construct=native_construct)
                return original_import(name)
            with patch.object(c, 'PUBLISHED_SHA', release_id['sha256']), \
                 patch.object(model.importlib, 'import_module', side_effect=fake_import), \
                 patch.object(torch.optim, 'AdamW', side_effect=AssertionError('inference optimizer')):
                obj, audit = model.construct(args)
            self.assertEqual(calls, [release])
            self.assertFalse(audit['final_restore']['stage1_checkpoint_loaded'])
            self.assertEqual(audit['logical_layers'], 47 if which == 'token_gate' else 32)
            self.assertFalse(any(m.training for m in obj.model.modules()))
            self.assertFalse(any(p.requires_grad for p in obj.model.parameters()))
            for n, v in obj.model.state_dict().items():
                self.assertTrue(torch.equal(v, saved['state_dict']['audio_lm.'+n]), n)

    def test_both_producer_contracts_and_full_state_no_optimizer_or_stage1(self):
        for which in c.MODELS:
            trained, saved = saved_payload(which)
            model.checkpoint_contract(saved, which)
            saved.pop('optimizer'); saved.pop('random_state_by_rank')
            path = self.folder/(which+'.ckpt'); torch.save(saved, path)
            fresh = tiny(which, real_audio=True)
            with patch.object(torch.optim, 'AdamW', side_effect=AssertionError('inference optimizer')):
                loaded = torch.load(path, weights_only=True, mmap=True)
                audit = model.restore_state(fresh.model, loaded, which)
            self.assertTrue(audit['loaded_values_exact'])
            self.assertEqual(audit['named_groups'], 3 if which == 'token_gate' else 2)
            for n, v in fresh.model.state_dict().items():
                self.assertTrue(torch.equal(v, saved['state_dict']['audio_lm.'+n]), n)
            if which == 'token_gate':
                self.assertTrue(fresh.model.text_model.model.model.shared_gate.linear.weight.count_nonzero())
                self.assertNotEqual(float(fresh.model.text_model.model.model.shared_gate.linear.bias[0]), -2.)

    def test_wrong_final_contract_and_state_are_rejected(self):
        for which in c.MODELS:
            _, saved = saved_payload(which)
            for key, value in [('schema_version', 204 if which == 'cot' else 203), ('route', 'wrong'),
                    ('total_step', 3125), ('cursor', [1, 0]), ('epochs', 2), ('precision', 'bfloat16'),
                    ('autocast', True), ('contract_sha256', 'wrong')]:
                bad = copy.deepcopy(saved); bad[key] = value
                with self.assertRaises(ValueError, msg=(which, key)): model.checkpoint_contract(bad, which)
            for kind in ['recipe', 'geometry', 'base', 'scheduler']:
                bad = copy.deepcopy(saved); training, _ = model.modules(which)
                if kind == 'recipe': bad['contract']['recipe']['epochs'] = 2
                elif kind == 'geometry': bad['contract']['geometry']['rows'] -= 1
                elif kind == 'base': bad['contract']['base_initialization']['sha256'] = 'd'*64
                else: bad['scheduler']['completed_updates'] -= 1
                bad['contract_sha256'] = training.digest(bad['contract'])
                with self.assertRaises(ValueError): model.checkpoint_contract(bad, which)
            for kind in ['missing', 'extra', 'shape', 'dtype', 'nan', 'frozen', 'alias', 'inventory', 'checksum']:
                bad = copy.deepcopy(saved); key = 'audio_lm.projector.linear1.weight'
                if kind == 'missing': bad['state_dict'].pop(key)
                elif kind == 'extra': bad['state_dict']['audio_lm.bad'] = torch.ones(1)
                elif kind == 'shape': bad['state_dict'][key] = torch.ones(1)
                elif kind == 'dtype': bad['state_dict'][key] = bad['state_dict'][key].half()
                elif kind == 'nan': bad['state_dict'][key][0, 0] = float('nan')
                elif kind == 'frozen': bad['state_dict']['audio_lm.sep_token'][0] += 1
                elif kind == 'alias': bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0, 0] += 1
                elif kind == 'inventory': bad['optimizer_inventory'][0].pop()
                else: bad['frozen_sha256'] = 'bad'
                with self.assertRaises(ValueError, msg=(which, kind)):
                    model.restore_state(tiny(which, real_audio=True).model, bad, which)


class Numerics(Case):
    def test_real32_47_explicit_reference_multiple_prefixes_eager_sdpa(self):
        for which in c.MODELS:
            for backend in ['eager', 'sdpa']:
                obj = tiny(which, backend)
                before = model.state_fingerprint(obj)
                params = {n: id(p) for n, p in obj.model.named_parameters()}
                with torch.inference_mode():
                    for length in [3, 17, 59]:
                        x = torch.randn(1, length, 16); mask = torch.ones(1, length, dtype=torch.long)
                        self.assertEqual(g.check_reference(obj, x, mask)['status'], 'PASS')
                        ids, checked = g.greedy(obj, x, mask, budget=6)
                        control, _ = g.greedy(obj, x, mask, budget=6, observers=False)
                        self.assertEqual(ids, control); self.assertEqual(checked, len(ids))
                self.assertEqual(before, model.state_fingerprint(obj))
                self.assertEqual(params, {n: id(p) for n, p in obj.model.named_parameters()})
                self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in obj.model.modules()))

    def test_real_bpe_exact_prompt_pruned7_and_59_965_bound(self):
        tokenizer = AutoTokenizer.from_pretrained(c.ROOT/'samsone356m_speech_stage2_cot/assets/smollm2-360m', local_files_only=True)
        mapping = {int(v): int(k) for k, v in c.read_json(c.ROOT/'samsone_stage1/prune_map.json').items()}
        ids = [mapping[i] for i in tokenizer(c.PROTOCOL['prompt'])['input_ids']]
        self.assertEqual(len(ids), 7); self.assertNotIn(0, ids)
        obj = tiny('cot')
        g.validate_prefix(obj, torch.zeros(1, 59, 16), torch.ones(1, 59), 965)
        for length, budget in [(60, 965), (59, 966)]:
            with self.assertRaises(ValueError): g.validate_prefix(obj, torch.zeros(1, length, 16), torch.ones(1, length), budget)

    def test_965_full_prefix_recompute_eos_only_and_cleanup_on_error(self):
        obj = tiny('cot'); lm = obj.model.text_model.model
        lengths = []
        def output(*_a, **kw):
            lengths.append(kw['inputs_embeds'].shape[1]); self.assertIs(kw['use_cache'], False)
            logits = torch.zeros(1, 1, 32); logits[0, 0, 1] = 1
            return SimpleNamespace(logits=logits, past_key_values=None)
        with torch.inference_mode(), patch.object(lm, 'forward', side_effect=output):
            ids, _ = g.greedy(obj, torch.zeros(1, 59, 16), torch.ones(1, 59), observers=False)
        self.assertEqual(len(ids), 965); self.assertEqual(lengths, list(range(59, 1024)))
        def eos(*_a, **_kw): return SimpleNamespace(logits=torch.zeros(1, 1, 32), past_key_values=None)
        with torch.inference_mode(), patch.object(lm, 'forward', side_effect=eos):
            self.assertEqual(g.greedy(obj, torch.zeros(1, 59, 16), torch.ones(1, 59), observers=False)[0], [0])
        with torch.inference_mode(), patch.object(lm, 'forward', side_effect=RuntimeError('injected')):
            with self.assertRaises(RuntimeError): g.greedy(obj, torch.zeros(1, 59, 16), torch.ones(1, 59))
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in obj.model.modules()))

    def test_prefix_real_native_combiner_and_full_first_sample_controls(self):
        # Prepared waveform/features/encoder are explicit fixtures. Native
        # combiner, actual Llama/recurrent, greedy, state audits are real.
        class Mono(torch.nn.Module):
            def forward(self, wave, mask): return wave.mean(0, keepdim=True), mask[:1]
        class Crop(torch.nn.Module):
            def forward(self, wave, mask): return wave, mask
        for which in c.MODELS:
            obj = tiny(which); obj.to_mono = Mono(); obj.crop_or_pad = Crop()
            def prepare_audio(_paths):
                wave = torch.ones(2, 400)*.1; wave, mask = obj.to_mono(wave, torch.ones_like(wave))
                wave, mask = obj.crop_or_pad(wave, mask)
                return dict(input_features=wave.mean().expand(1, 50, 384).clone())
            obj._prepare_audio = prepare_audio
            obj._tokenize = lambda text: obj.model.text_model.tokenizer([text])
            lm = obj.model.text_model.model
            # Guarantee early EOS using a real lm_head tensor, avoiding965 tiny
            # forwards here; the exact965 budget is covered independently above.
            with torch.no_grad(): lm.lm_head.weight.zero_()
            out = g.generate(obj, self.folder/'explicit_audio_fixture', first=True)
            self.assertEqual(out['generated_token_ids'], [0]); self.assertEqual(out['prefix_tokens'], 59)
            self.assertEqual(out['first_sample_check']['status'], 'PASS')
            self.assertEqual(out['audio_encoder_calls'], 1); self.assertEqual(out['projector_calls'], 1)


class Durability(Case):
    def test_worker_two_complete_runs_resume_zero_and_input_identity_rejection(self):
        # Full worker/control flow with1289 metadata rows per model. Model
        # loading, audio IO and generation are explicit fixtures in this test.
        sources = ['RAVDESS']*80+['JL-Corpus']*384+['MEAD']*825
        catalog = [dict(utt_id=f'id{i}', row_index=i, source=sources[i], prepared_audio={}) for i in range(c.ROWS)]
        audio = self.folder/'fixture.wav'; audio.write_bytes(b'explicit encoded fixture')
        base = self.folder/'release'; base.write_bytes(b'release fixture')
        checkpoint = self.folder/'final'; checkpoint.write_bytes(b'checkpoint fixture')
        calls = []
        source = {'explicit_source': 'a'*64}
        for which in c.MODELS:
            args = c.jobs(c.parse([which, '--output-root', str(self.folder/'outputs')]))[0]
            args.checkpoint = checkpoint; args.base_checkpoint = base
            audit = dict(checkpoint_sha256=c.file_sha(checkpoint))
            bound = dict(source=source, checkpoint=c.identity(checkpoint), base_checkpoint_sha256=c.file_sha(base),
                model=which, protocol=c.PROTOCOL)
            checked = dict(binding=bound, prompt=dict(prompt='fixed_fixture'))
            def fake_generate(_obj, path, *, first=False):
                index = sum(m == which for m in calls); calls.append(which)
                self.assertEqual(path, audio); self.assertEqual(first, index == 0)
                result = fixture_row(index, sources[index])
                for k in ('row_index', 'utt_id', 'source'): result.pop(k)
                return result
            with patch.object(c, 'source_identity', return_value=source), \
                 patch.object(data, 'prepare', return_value=(catalog, dict(dataset='explicit_fixture'))), \
                 patch.object(data, 'check_audio', return_value=audio), \
                 patch.object(model, 'construct', return_value=(object(), audit)), \
                 patch.object(preflight, 'binding', return_value=bound), \
                 patch.object(g, 'prompt_audit', return_value=checked['prompt']), \
                 patch.object(g, 'generate', side_effect=fake_generate), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(worker.run(args, checked, device='cpu')['status'], 'GENERATION_PASS')
                before = len(calls)
                self.assertEqual(worker.run(args, checked, device='cpu')['status'], 'GENERATION_PASS')
                self.assertEqual(len(calls), before)
                bad = copy.deepcopy(checked); bad['binding']['source'] = {'other': 'b'*64}
                with self.assertRaises(ValueError): worker.run(args, bad, device='cpu')
            self.assertEqual(c.read_json(args.output_dir/'generation_report.json')['counts'], c.COUNTS)
        self.assertEqual(len(calls), 2578)

    def test_parser_fixed_before_scoring_and_invalid_denominator(self):
        self.assertEqual(storage.parse_reply('<answer>  Hello!  </answer>')['reply'], 'Hello!')
        for text in ['', 'hello', '<answer>', '<answer></answer>', '<answer>x</answer><answer>y</answer>', '</answer>x<answer>']:
            self.assertEqual(storage.parse_reply(text)['reply'], '')
        self.assertTrue(storage.parse_reply('<think>why</think><answer>yes</answer>')['full_format_valid'])
        self.assertFalse(storage.parse_reply('<answer>yes</answer>')['full_format_valid'])
        # A completed answer stays usable even when later text exhausts budget.
        self.assertEqual(storage.parse_reply('<think>x</think><answer>yes</answer>unfinished')['reply'], 'yes')

    def test_full1289_journal_partial_tail_reuse_export_and_corruption(self):
        folder = self.folder/'run'; folder.mkdir()
        binding = dict(model='cot', data='fixture'); digest = c.sha(binding)
        storage.bind(folder, binding)
        catalog = [dict(utt_id=f'id{i}') for i in range(c.ROWS)]
        journal = folder/'raw_generations.jsonl'
        sources = ['RAVDESS']*80+['JL-Corpus']*384+['MEAD']*825
        for i in range(13): storage.append(journal, fixture_row(i, sources[i]), digest)
        with journal.open('ab') as f: f.write(b'{"partial":')
        rows = storage.recover(journal, digest, catalog); self.assertEqual(len(rows), 13)
        self.assertEqual(len(list(folder.glob('*.bak'))), 1)
        for i in range(13, c.ROWS): storage.append(journal, fixture_row(i, sources[i]), digest)
        rows = storage.recover(journal, digest, catalog)
        report = storage.finalize(folder, rows, catalog, digest, dict(checkpoint_sha256='a'*64))
        self.assertEqual(report['rows'], 1289); self.assertEqual(len(c.read_json(folder/'predictions_for_judge.json')), 1289)
        before = journal.read_bytes(); self.assertEqual(len(storage.recover(journal, digest, catalog)), 1289)
        self.assertEqual(before, journal.read_bytes())
        with self.assertRaises(ValueError): storage.recover(journal, 'other_model', catalog)
        with self.assertRaises(ValueError): storage.bind(folder, dict(model='token_gate'))
        with journal.open('ab') as f: f.write(b'{}\n')
        with self.assertRaises(ValueError): storage.recover(journal, digest, catalog)

    def test_path_safety_audio_sha_and_cross_model_inputs(self):
        audio = self.folder/'audio'; audio.mkdir(); (audio/'x.wav').write_bytes(b'explicit_io_fixture')
        row = dict(utt_id='id', prepared_audio=dict(storage='source_root', path='x.wav', **c.identity(audio/'x.wav')))
        self.assertEqual(data.check_audio(row, audio, audio), audio/'x.wav')
        (audio/'x.wav').write_bytes(b'changed')
        with self.assertRaises(ValueError): data.check_audio(row, audio, audio)
        for relative in ['../x', '/x', 'C:/x', '..\\x']:
            with self.assertRaises(ValueError): data.within(audio, relative)
        r = fixture_row(0)
        storage.shared_inputs(self.folder/'shared', r); storage.shared_inputs(self.folder/'shared', r)
        bad = copy.deepcopy(r); bad['input_fingerprints']['waveform'] = 'changed'
        with self.assertRaises(ValueError): storage.shared_inputs(self.folder/'shared', bad)


class Submission(Case):
    def test_cpu_preflight_and_node_config_roundtrip_without_stage1_data(self):
        args = c.jobs(c.parse(['cot', '--output-root', str(self.folder)]))[0]
        audit = dict(checkpoint_bytes=111, checkpoint_sha256='a'*64, base_checkpoint_sha256='b'*64)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ''}), \
             patch.object(data, 'prepare', return_value=([dict(utt_id='id')]*c.ROWS, dict(seal=c.SEAL))), \
             patch.object(model, 'construct', return_value=(object(), audit)), \
             patch.object(g, 'prompt_audit', return_value=dict(prompt_token_ids=[3]*7)), \
             patch.object(preflight, 'environment', return_value=dict(explicit_fixture=True)), \
             contextlib.redirect_stdout(io.StringIO()):
            checked = preflight.prepare(args)
        path = self.folder/'config.json'; c.write_json(path, checked)
        loaded, original = preflight.load(path)
        self.assertEqual(loaded.checkpoint, args.checkpoint); self.assertEqual(original, checked)
        checked['binding']['checkpoint']['sha256'] = 'c'*64; c.write_json(path, checked)
        with self.assertRaises(ValueError): preflight.load(path)

    def test_check_args_no_ml_assets_or_mutation_and_exact_resources(self):
        script = "import sys; sys.path.insert(0,sys.argv[1]); from samsone_speech_sdeval_generation.submit import main; main(['all','--check-args']); assert not any(n in sys.modules for n in ['torch','transformers','soundfile','openai'])"
        result = subprocess.run([sys.executable, '-B', '-c', script, str(c.ROOT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        jobs = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([j['args']['model'] for j in jobs], ['cot', 'token_gate'])
        for j in jobs:
            cmd = j['command']
            for key, value in [('-p', 'pdgpu-3090'), ('-c', '8'), ('-m', '32G'), ('-g', '1'), ('-n', '1')]:
                self.assertEqual(cmd[cmd.index(key)+1], value)
            self.assertEqual(j['protocol']['max_new_tokens'], 965)
        self.assertNotEqual(jobs[0]['args']['output_dir'], jobs[1]['args']['output_dir'])

    def test_cpu_processes_finish_before_vc_and_failure_isolation(self):
        calls = []
        def fake_run(command, **kwargs):
            if command[0] == 'vc':
                calls.append('vc'); return SimpleNamespace(returncode=0, stdout='fixture submit', stderr='')
            calls.append('cpu')
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            request = c.read_json(command[command.index('--request')+1])
            checked = dict(status='READY_FOR_GPU', args=request, binding=dict(model=request['model']), prompt=dict(ids=[1]*7))
            checked['seal_sha256'] = c.sha(checked)
            c.write_json(command[command.index('--config')+1], checked)
            return SimpleNamespace(returncode=0)
        with patch.object(c, 'ROOT', self.folder), patch.object(submit.subprocess, 'run', side_effect=fake_run), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(submit.main(['all']), 0)
        self.assertEqual(calls, ['cpu', 'cpu', 'vc', 'vc'])
        calls.clear()
        def failed(command, **kw):
            if command[0] != 'vc' and not calls:
                calls.append('failed_cpu'); return SimpleNamespace(returncode=9)
            return fake_run(command, **kw)
        with patch.object(c, 'ROOT', self.folder), patch.object(submit.subprocess, 'run', side_effect=failed), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(submit.main(['all']), 1)
        self.assertEqual(calls, ['failed_cpu', 'cpu', 'vc'])

    def test_optional_gpu_environment_selection_before_torch_import(self):
        for env in [{}, {'NVIDIA_VISIBLE_DEVICES': 'GPU-container-fixture'}, {'CUDA_VISIBLE_DEVICES': ''}]:
            with patch.dict(os.environ, env, clear=True):
                selection = worker.bind_gpu()
                self.assertEqual(selection['selection_source'], 'container_runtime')
                self.assertEqual(dict(os.environ), env)
        for visible in ['3', 'GPU-uuid-fixture', '0,1']:
            with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': visible, 'GPU_DEVICE_ORDINAL': '7'}, clear=True):
                self.assertEqual(worker.bind_gpu()['selection_source'], 'CUDA_VISIBLE_DEVICES')
                self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], visible)
        with patch.dict(os.environ, {'GPU_DEVICE_ORDINAL': '3'}, clear=True):
            worker.bind_gpu(); self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '3')
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '', 'GPU_DEVICE_ORDINAL': '3'}, clear=True):
            worker.bind_gpu(); self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '3')
        script = "import sys; sys.path.insert(0,sys.argv[1]); from samsone_speech_sdeval_generation.worker import bind_gpu; bind_gpu(); assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable, '-B', '-c', script, str(c.ROOT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_container_single_cuda_device_allowed_without_scheduler_variables(self):
        for env in [{}, {'NVIDIA_VISIBLE_DEVICES': '3'}, {'NVIDIA_VISIBLE_DEVICES': 'GPU-container-fixture'},
                    {'CUDA_VISIBLE_DEVICES': '0,1'}]:
            with patch.dict(os.environ, env, clear=True), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'device_count', return_value=1), \
                 patch.object(torch.cuda, 'set_device') as selected, \
                 patch.object(torch.cuda, 'get_device_name', return_value='explicit CUDA fixture'):
                audit = worker.validate_gpu(worker.bind_gpu())
                self.assertEqual(audit['status'], 'GPU_READY'); self.assertEqual(audit['device'], 'cuda:0')
                selected.assert_called_once_with(0)
                self.assertEqual(dict(os.environ), env)

    def test_zero_or_multiple_cuda_devices_fail_before_model_or_config_load(self):
        for available, count in [(False, 0), (True, 0), (True, 2), (True, 8)]:
            with patch.dict(os.environ, {}, clear=True), \
                 patch.object(torch.cuda, 'is_available', return_value=available), \
                 patch.object(torch.cuda, 'device_count', return_value=count), \
                 patch.object(torch.cuda, 'set_device') as selected, \
                 patch.object(preflight, 'load') as config_load, patch.object(worker, 'run') as execute, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'exactly one usable CUDA-visible device'):
                    worker.main(['--config', str(self.folder/'not-loaded.json')])
                selected.assert_not_called(); config_load.assert_not_called(); execute.assert_not_called()

    def test_worker_startup_validates_container_gpu_before_loading_model(self):
        checked = dict(explicit_preflight_fixture=True); args = object()
        with patch.dict(os.environ, {'NVIDIA_VISIBLE_DEVICES': 'GPU-container-fixture'}, clear=True), \
             patch.object(torch.cuda, 'is_available', return_value=True), \
             patch.object(torch.cuda, 'device_count', return_value=1), \
             patch.object(torch.cuda, 'set_device') as selected, \
             patch.object(torch.cuda, 'get_device_name', return_value='explicit CUDA fixture'), \
             patch.object(preflight, 'load', return_value=(args, checked)), \
             patch.object(worker, 'run') as execute, contextlib.redirect_stdout(io.StringIO()) as log:
            self.assertEqual(worker.main(['--config', str(self.folder/'fixture.json')]), 0)
        selected.assert_called_once_with(0)
        self.assertIn('GPU_BINDING', log.getvalue())
        execute.assert_called_once()
        self.assertEqual(execute.call_args.args, (args, checked))
        self.assertEqual(execute.call_args.kwargs['gpu_binding']['cuda_device_count'], 1)


if __name__ == '__main__':
    unittest.main()
