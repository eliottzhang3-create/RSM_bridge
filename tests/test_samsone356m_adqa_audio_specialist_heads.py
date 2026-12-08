"""Offline scientific/production-flow checks; remote checkpoint, CUDA and vc are unavailable."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_adqa_audio_specialist_heads import (
    config, arguments, prepare, runtime, storage, analyze, admission, submit, extract, gold)

ROOT = Path(__file__).resolve().parents[1]


def tokenizer():
    t = AutoTokenizer.from_pretrained(common.ROOT/'samsone356m_eval/assets/smollm2-360m', local_files_only=True)
    t.pad_token = t.eos_token
    mapping = {int(v): int(k) for k, v in storage.read(common.PACKAGE/'prune_map.json').items()}
    return t, mapping


def records(n=40):
    rows = []
    for i in range(n):
        count = 2+i % 4
        choices = [f'choice{j}' for j in range(count)]
        r = dict(index=i, source_index=i, id=str(i), group=f'{count}_options',
                 choice_count=count, slot_count=count, original_record={},
                 question='Which sound?', choices=choices, gold_index=i % count,
                 audio={'path': f'recording_{i//2}.wav'}, prompt='which sound?',
                 prompt_normalized='which sound? answer: ',
                 prompt_ids=[1]*(10+i % 5), readout=52+10+i % 5-1,
                 choice_valid_mask=[True]*count, candidate_token_ids=list(range(55, 55+count)))
        rows.append(r)
    prepare.split(rows)
    for r in rows:
        r['record_sha256'] = common.sha(r)
    return rows


def condition(r, correct=True):
    valid = [i for i, v in enumerate(r['choice_valid_mask']) if v]
    p = r['gold_index'] if correct else valid[(valid.index(r['gold_index'])+1) % len(valid)]
    return dict(audio_mass=np.full((32, 15), .2).tolist(),
                option_logits=[None if i not in valid else 2. if i == p else 1. for i in range(len(r['choices']))],
                prediction=p, correct=int(correct), prefix_length=r['readout']+1,
                waveform=dict(samples=480000, valid_samples=12345, channels=1))


def manifest(rows):
    partition = {s: {'ids': [r['id'] for r in rows if r['split'] == s]} for s in ('calibration', 'evaluation')}
    return storage.sealed(dict(protocol=config.protocol(), records=rows, split=partition, sources={}))


def args(folder, extra=()):
    return arguments.parse(['--dataset-dir', str(folder/'ADQA'), '--output-dir', str(folder/'out'),
                            '--manifest', str(folder/'data/manifest.json'),
                            '--bootstrap-repeats', '24', '--random-repeats', '24', *extra])


def source_fixture(folder):
    a = args(folder); a.dataset_dir.mkdir(parents=True)
    audio_dir = a.dataset_dir/'eval_audios'; audio_dir.mkdir()
    for i in range(8):
        (audio_dir/f'clip{i}.wav').write_bytes(b'explicit encoded-audio fixture, not decoded')
    raw = []
    for i in range(3000):
        choices = [f'choice{j}' for j in range(2+i % 4)]
        raw.append(dict(id=f'eval_{i+1:04d}', audio_path=f'eval_audios/clip{i % 8}.wav',
                        question_text='What SOUND?', multi_choice=choices, answer=choices[-1], extra={'kept': True}))
    write_source(a, raw)
    return a, raw


def write_source(a, raw):
    a.metadata_json.write_text(''.join(json.dumps(r)+'\n' for r in raw), encoding='utf-8', newline='\n')


class InputContract(unittest.TestCase):
    def test_real_tokenizer_native_prompt_no_added_instruction_and_empty_slots(self):
        from samsone.inference.models import Samsone356M
        t, mapping = tokenizer()
        p = prepare.prompt('Why CAFÉ?    Check ### ---.', ['Red---bird', '', 'Rain'], t, mapping,
                           Samsone356M._normalise_prompt)
        base = 'Why CAFÉ?    Check ### ---. a) Red---bird b)  c) Rain'
        self.assertEqual(p['prompt'], base)
        self.assertEqual(p['prompt_normalized'], Samsone356M._normalise_prompt(base)+' answer: ')
        self.assertNotIn('reply', p['prompt_normalized'])
        self.assertEqual(p['candidate_token_ids'], [55, None, 57])
        self.assertEqual(p['prompt_original_ids'], t.encode(p['prompt_normalized']))
        self.assertEqual(p['readout'], 52+len(p['prompt_ids'])-1)
        self.assertFalse(any(i in t.all_special_ids for i in p['prompt_original_ids']))

    def test_grouped_split_reproducible_balanced_and_preserves_order(self):
        a, b = records(1000), records(1000)
        self.assertEqual(a, b)
        self.assertEqual([r['id'] for r in a], list(map(str, range(1000))))
        cal = {r['audio']['path'] for r in a if r['split'] == 'calibration'}
        ev = {r['audio']['path'] for r in a if r['split'] == 'evaluation'}
        self.assertFalse(cal & ev)
        self.assertLess(abs(sum(r['split'] == 'calibration' for r in a)-600), 5)
        for group in config.STRATA:
            self.assertLess(abs(sum(r['split'] == 'calibration' and r['group'] == group for r in a)-150), 3)
        with self.assertRaises(ValueError):
            prepare.split([dict(r, audio={'path': 'same'}) for r in a])

    def test_full3000_prepare_native_tokens_gt_audit_duplicate_distractors_and_no_audio_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, raw = source_fixture(Path(tmp))
            raw[0].update(multi_choice=['None', 'None', 'Unreleased stop', 'Fully released'], answer='Fully released')
            raw[1].update(multi_choice=['red', 'red', 'blue'], answer='red')
            raw[2]['answer'] = 'not listed'
            raw[3].update(multi_choice=['first', '', 'third'], answer='third')
            write_source(a, raw)
            real_sha = common.file_sha
            def protected_sha(path):
                if Path(path).suffix == '.wav':
                    raise AssertionError('no audio content hashing')
                return real_sha(path)
            with patch.object(common, 'file_sha', side_effect=protected_sha):
                value = prepare.ensure(a)
                self.assertEqual(value['dataset_root'], config.canonical(a.dataset_dir))
                (a.dataset_dir/'eval_audios/clip0.wav').write_bytes(b'changed nonempty audio bytes are intentionally not hashed')
                self.assertEqual(prepare.ensure(a), value)
                self.assertEqual(len(value['records']), 2998)
                self.assertEqual(value['gold_audit']['source_rows'], 3000)
                self.assertEqual(value['gold_audit']['excluded'][0]['original_record'], raw[1])
                self.assertEqual(value['gold_audit']['retained_duplicate_distractor_rows'], 1)
                self.assertTrue(all('reply only' not in r['prompt_normalized'] for r in value['records']))
                self.assertEqual(value['records'][0]['gold_index'], 3)
                self.assertEqual(value['records'][0]['choices'][:2], ['None', 'None'])
                self.assertEqual(value['records'][1]['source_index'], 3)
                self.assertEqual(value['records'][1]['source_line'], 4)
                self.assertEqual(value['records'][1]['candidate_token_ids'], [55, None, 57])
                self.assertEqual(value['records'][1]['choice_count'], 2)
                self.assertEqual(value['records'][1]['slot_count'], 3)
                self.assertEqual(value['records'][0]['original_record'], raw[0])
                self.assertEqual(value['records'][0]['audio']['path'], 'eval_audios/clip0.wav')
                self.assertNotIn('audio_source_sha256', value['records'][0])
                self.assertFalse(value['source_audit']['audio_content_hashed'])
                self.assertEqual(value['source_audit']['unique_audio_paths'], 8)
                saved = a.manifest.read_bytes()
                raw[0]['question_text'] = 'Changed question?'
                write_source(a, raw)
                with self.assertRaisesRegex(ValueError, 'differences saved'):
                    prepare.ensure(a)
                self.assertEqual(saved, a.manifest.read_bytes())
                # A shared external metadata file must not let a different dataset
                # root silently reuse old pairs, even with identical relative names.
                raw[0]['question_text'] = 'What SOUND?'; write_source(a, raw)
                other = Path(tmp)/'ADQA_other'; (other/'eval_audios').mkdir(parents=True)
                for i in range(8):
                    (other/f'eval_audios/clip{i}.wav').write_bytes(b'explicit second data root')
                a.dataset_dir = other
                with self.assertRaisesRegex(ValueError, 'differences saved'):
                    prepare.ensure(a)
                self.assertEqual(saved, a.manifest.read_bytes())
                changes = [d for p in a.manifest.parent.glob('*.mismatch-*.json')
                           for d in storage.read(p)['differences']]
                self.assertTrue(any(d['path'] == '$.dataset_root' for d in changes))

    def test_metadata_structure_paths_and_coverage_errors_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, raw = source_fixture(Path(tmp))
            mutations = [dict(id=raw[0]['id']), dict(audio_path='../outside.wav'),
                         dict(audio_path='/absolute.wav'), dict(audio_path='eval_audios\\bad.wav'),
                         dict(audio_path='eval_audios/missing.wav'), dict(question_text=''),
                         dict(multi_choice=['valid', None])]
            for change in mutations:
                with self.subTest(change=change):
                    changed = copy.deepcopy(raw); changed[1].update(change); write_source(a, changed)
                    with self.assertRaisesRegex(ValueError, 'ADQA metadata line 2'):
                        prepare.read_source(a)
            write_source(a, raw[:-1])
            with self.assertRaisesRegex(ValueError, '3000 source rows'):
                prepare.read_source(a)
            a.metadata_json.write_text('{bad}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'ADQA metadata line 1'):
                prepare.read_source(a)

    def test_all_bad_gt_full_audit_and_body_first_matching(self):
        raw = [dict(id=str(i), question_text='Question?', multi_choice=['red', 'red'], answer='red') for i in range(3000)]
        with self.assertRaises(gold.GoldAuditError) as cm:
            gold.audit_rows(raw)
        self.assertEqual(cm.exception.gold_audit['excluded_rows'], 3000)
        self.assertEqual(cm.exception.gold_audit['retained_rows'], 0)
        self.assertEqual(gold.slot('a', ['blue', 'a']), 1)
        self.assertEqual(gold.slot('D) Fully released', ['None', 'None', 'Unreleased stop', 'Fully released']), 3)

    def test_dataset_relative_identity_runtime_resolution_and_no_double_audio_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); a, _ = source_fixture(folder)
            path, key = prepare.resolve_audio(a, 'eval_audios/clip0.wav')
            self.assertEqual(key, 'eval_audios/clip0.wav')
            self.assertEqual(path, (a.dataset_dir/key).resolve())
            r = {'audio': {'path': key}, 'id': 'test'}
            actual = prepare.runtime_record(a, r)
            self.assertEqual(actual['audio']['path'], str(path))
            self.assertEqual(r['audio']['path'], key)
            other = folder/'another_mount'; (other/'eval_audios').mkdir(parents=True)
            (other/key).write_bytes(path.read_bytes()); a.dataset_dir = other
            self.assertEqual(prepare.runtime_record(a, r)['audio']['path'], str((other/key).resolve()))
            self.assertEqual(r['audio']['path'], key)

    def test_alias_and_json_identity_roundtrip_and_actual_difference(self):
        alias = '/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
        self.assertEqual(config.canonical(alias+'/x'), str(config.REMOTE)+'/x')
        self.assertEqual(config.canonical(alias+'2/x'), alias+'2/x')
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'identity.json'
            value = {'id2label': {0: 'a', 1: 'b'}}
            stable = storage.freeze(p, value)
            self.assertEqual(stable, storage.freeze(p, value))
            with self.assertRaisesRegex(ValueError, 'differences saved'):
                storage.freeze(p, {'id2label': {0: 'changed'}})
            self.assertEqual(storage.read(p), stable)


class AttentionNumerics(unittest.TestCase):
    def test_independent_full_matrix_rope_gqa_reference_fp32_bf16_and_mask(self):
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        torch.manual_seed(312)
        conf = LlamaConfig(hidden_size=960, num_attention_heads=15, num_key_value_heads=5, rope_theta=100000)
        rotary = LlamaRotaryEmbedding(conf)
        for dtype in (torch.float32, torch.bfloat16):
            q = torch.randn(1, 15, 73, 64).to(dtype); k = torch.randn(1, 5, 73, 64).to(dtype)
            cos, sin = rotary(q[:, 0], torch.arange(73)[None, :])
            # Independent RoPE, KV-head indexing and full QxK reference.
            def rotate(x):
                return torch.cat((-x[..., 32:], x[..., :32]), -1)
            qr = q*cos[:, None]+rotate(q)*sin[:, None]
            kr = k*cos[:, None]+rotate(k)*sin[:, None]
            indexed = kr[:, torch.arange(15)//3]
            full = torch.einsum('bhid,bhjd->bhij', qr.float(), indexed.float())/8
            mask = torch.zeros(1, 1, 73, 73).masked_fill(~torch.ones(73, 73, dtype=torch.bool).tril(), float('-inf'))
            mask[..., -1, 0] = float('-inf')
            expected = (full+mask).softmax(-1)[0, :, -1]
            actual = runtime.attention_row(q, k, cos, sin, 1/8, mask)
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(actual.sum(-1), torch.ones(15), atol=2e-7, rtol=2e-6)
            self.assertTrue((actual[:, 0] == 0).all())
            self.assertFalse(torch.equal(actual[0], actual[1]))
            unmasked = runtime.attention_row(q, k, cos, sin, 1/8)
            torch.testing.assert_close(unmasked, full.softmax(-1)[0, :, -1], atol=2e-7, rtol=2e-6)

    def test_readonly_observer_vs_native_eager_attention_and_cleanup_on_failure(self):
        torch.manual_seed(42)
        for backend in ('sdpa', 'eager'):
            lm = LlamaForCausalLM(LlamaConfig(hidden_size=48, intermediate_size=64, num_hidden_layers=4,
                 num_attention_heads=6, num_key_value_heads=2, vocab_size=100, attention_dropout=0.)).eval()
            lm.set_attn_implementation(backend)
            value = torch.randn(1, 67, 48); mask = torch.ones(1, 67, dtype=torch.long)
            with torch.inference_mode():
                plain = lm(inputs_embeds=value, attention_mask=mask, use_cache=False).logits
                with runtime.Observer(lm.model) as observer:
                    result = lm(inputs_embeds=value, attention_mask=mask, use_cache=False,
                                output_attentions=(backend == 'eager'))
                torch.testing.assert_close(plain, result.logits, atol=0, rtol=0)
                self.assertEqual(observer.trace, list(range(4)))
                if backend == 'eager':
                    for i in range(4):
                        expected = result.attentions[i][0, :, -1, 1:51].sum(-1)
                        torch.testing.assert_close(observer.rows[i], expected)
                with self.assertRaisesRegex(RuntimeError, 'injected'):
                    with runtime.Observer(lm.model):
                        raise RuntimeError('injected')
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in lm.modules()))

    def test_real_native32_960_bf16_public_prefix_matched_silence_and_observation(self):
        from samsone.inference.models import Samsone356M
        from samsone.models.text.lm import HuggingFaceLM, GenerationConfig
        from samsone.models.multimodal import AudioLM
        from samsone.models.projectors import NonLinearProjector
        from samsone.models.audio import AudioEncoderWithPooling, WhisperAudioEncoder
        from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
        from samsone.data.preprocessing.audio import WhisperFeatureExtractor, ToMono, CropOrPad
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        torch.manual_seed(8)
        t, mapping = tokenizer()
        text = HuggingFaceLM.__new__(HuggingFaceLM); torch.nn.Module.__init__(text)
        text.model = LlamaForCausalLM(LlamaConfig(hidden_size=960, intermediate_size=32, num_hidden_layers=32,
                 num_attention_heads=15, num_key_value_heads=5, vocab_size=34111, tie_word_embeddings=True,
                 rope_theta=100000, rms_norm_eps=1e-5)).eval().to(torch.bfloat16)
        text.model.set_attn_implementation('sdpa')
        text.embedding_layer = text.model.get_input_embeddings(); text.tokenizer = t
        text.tokens_map = {v: k for k, v in mapping.items()}; text.generation_config = GenerationConfig()
        encoder = WhisperAudioEncoder.__new__(WhisperAudioEncoder); torch.nn.Module.__init__(encoder)
        encoder.encoder = WhisperEncoder(WhisperConfig(d_model=384, encoder_layers=4,
                   encoder_attention_heads=6, encoder_ffn_dim=64, max_source_positions=1500, num_mel_bins=80))
        obj = Samsone356M.__new__(Samsone356M)
        obj.model = AudioLM(AudioEncoderWithPooling(encoder, FixedLengthAudioEmbeddingsPooler(50)),
                            NonLinearProjector(384, 960, dropout_p=.5), text).to(torch.bfloat16).eval().requires_grad_(False)
        obj.device = torch.device('cpu'); obj.dtype = torch.bfloat16; obj.max_new_tokens = 100
        obj._original_to_pruned_token_id = mapping
        obj.feature_extractor = WhisperFeatureExtractor(str(common.WHISPER_CONFIG_DIR), sample_rate=16000)
        obj.to_mono = ToMono(); obj.crop_or_pad = CropOrPad(480000)
        engine = runtime.Runtime(obj)
        with tempfile.TemporaryDirectory() as tmp:
            import soundfile as sf
            path = Path(tmp)/'stereo8k.wav'
            wave = np.stack([np.sin(np.arange(800)/20), np.cos(np.arange(800)/31)], 1).astype(np.float32)*.1
            sf.write(path, wave, 8000, subtype='PCM_16')
            r = dict(audio={'path': str(path)}, question='What SOUND?', choices=['rain', '', 'music'], gold_index=0)
            r.update(prepare.prompt(r['question'], r['choices'], t, mapping, obj._normalise_prompt))
            clean = engine.prefix(r); silent = engine.prefix(r, silence=True)
            self.assertEqual(clean['waveform'], silent['waveform'])
            self.assertEqual(clean['waveform']['valid_samples'], 1600)
            self.assertTrue(torch.equal(clean['prefix'][:, 52:], silent['prefix'][:, 52:]))
            self.assertFalse(torch.equal(clean['prefix'][:, 1:51], silent['prefix'][:, 1:51]))
            diagnostics = engine.controls(clean)
            self.assertEqual(diagnostics['observer_max_abs'], 0)
            self.assertEqual(diagnostics['repeat_max_abs'], 0)
            measured = engine.measure(r, clean)
            storage.validate_condition(measured, r)
            self.assertIsNone(measured['option_logits'][1])
            self.assertEqual(np.asarray(measured['audio_mass']).shape, (32, 15))
            engine.verify_parameters()
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))


class ScientificStatistics(unittest.TestCase):
    def test_statistics_match_mmar_reference_on_same_observations(self):
        from samsone356m_mmar_audio_specialist_heads import analyze as reference, config as old_config
        rows = records(100); rng = np.random.default_rng(91); observed = []
        for i, r in enumerate(rows):
            original = condition(r, i % 3 == 0)
            original['audio_mass'] = rng.uniform(.01, .9, size=(32, 15)).tolist()
            observed.append(dict(audio=original, silence=condition(r, i % 2 == 0)))
        result = analyze.statistics(rows, observed, [10, 20, 30], 20, 32, 32)
        old_rows = [dict(r, group=list(old_config.GROUPS)[r['choice_count']-2]) for r in rows]
        previous = reference.statistics(old_rows, observed, [10, 20, 30], 20, 32, 32)
        np.testing.assert_array_equal(result['rho'], previous['rho'])
        self.assertEqual(result['topk'], previous['topk'])
        self.assertEqual(result['layer_rows'], previous['layer_rows'])
        self.assertEqual(result['random_auc'], previous['random_auc'])

    def test_choice_count_diagnostics_and_only_explicit_metadata_labels(self):
        rows = records(60)
        for i, r in enumerate(rows):
            if i % 3:
                r['original_record'] = {'category': 'provided_category', 'source': 'provided_source'}
        observed = [dict(audio=condition(r, i % 2 == 0), silence=condition(r, i % 3 == 0)) for i, r in enumerate(rows)]
        result = analyze.statistics(rows, observed, [10, 20, 30], 20, 8, 8)
        report = result['summary']['validation']['20']
        self.assertNotIn('categories', report)
        self.assertEqual(set(report['choice_count_groups']), set(config.STRATA))
        self.assertEqual(sum(v['rows'] for v in report['choice_count_groups'].values()), result['summary']['evaluation_rows'])
        self.assertEqual(set(report['original_metadata_groups']), {'category', 'source'})
        for field in ('category', 'source'):
            entry = report['original_metadata_groups'][field]
            self.assertEqual(entry['rows_with_label']+entry['rows_without_label'], result['summary']['evaluation_rows'])
        self.assertEqual(analyze.metadata_diagnostics(records(4), np.array([0, 1, 0, 1]), None,
                                                     np.array([True, False, True, False])), {})

    def test_signed_global_topk_independent_pearson_and_auc_ties(self):
        y = np.asarray([0, 1, 0, 1, 1, 0])
        x = np.stack([y, -y, np.ones(6), [1, 2, 4, 3, 5, 6]], axis=1)
        rho = analyze.correlation(x, y)
        self.assertAlmostEqual(rho[0], 1); self.assertAlmostEqual(rho[1], -1)
        self.assertTrue(np.isnan(rho[2]))
        self.assertAlmostEqual(rho[3], np.corrcoef(x[:, 3], y)[0, 1])
        self.assertEqual(analyze.top(rho, 2).tolist(), [0, 1])
        self.assertEqual(analyze.auc(y, y), 1)
        self.assertEqual(analyze.auc(y, np.ones(6)), .5)
        self.assertIsNone(analyze.auc(np.zeros(6), y))
        self.assertIsNone(analyze.top(rho, 4))
        w = np.asarray([2, 1, 3, 1, 1, 2]); idx = np.repeat(np.arange(6), w)
        weighted = analyze.correlation(x-x.mean(0), y, w)
        np.testing.assert_allclose(weighted, analyze.correlation(x[idx], y[idx]), atol=1e-12, equal_nan=True)

    def test_no_holdout_leakage_bootstrap_layer_totals_and_negative_head(self):
        rows = records(100); rng = np.random.default_rng(123)
        observed = []
        for i, r in enumerate(rows):
            y = int(i % 3 == 0)
            original = condition(r, bool(y)); silent = condition(r, not bool(y))
            mass = rng.uniform(.05, .4, 480)
            mass[0] = .7 if y else .1; mass[31*15+14] = .1 if y else .7
            mass[3] = .2
            original['audio_mass'] = mass.reshape(32, 15).tolist()
            observed.append(dict(audio=original, silence=silent))
        result = analyze.statistics(rows, observed, [10, 20, 30], 20, 32, 32)
        chosen = result['topk']['20']['heads']
        self.assertEqual((chosen[0]['layer'], chosen[0]['head_index']), (1, 0))
        self.assertEqual((chosen[1]['layer'], chosen[1]['head_index']), (32, 14))
        self.assertEqual(result['head_rows'][3]['validity'], 'UNDEFINED_CONSTANT_HEAD_OR_LABEL')
        for k in (10, 20, 30):
            layer = [r for r in result['layer_rows'] if r['k'] == k]
            self.assertEqual(len(layer), 32); self.assertEqual(sum(r['count'] for r in layer), k)
            self.assertTrue(all(sum(v) == k for v in result['bootstrap_counts'][k]))
        altered = copy.deepcopy(observed)
        for i, r in enumerate(rows):
            if r['split'] == 'evaluation':
                altered[i]['audio']['correct'] = 1-altered[i]['audio']['correct']
                altered[i]['audio']['audio_mass'] = np.full((32, 15), .999).tolist()
        other = analyze.statistics(rows, altered, [10, 20, 30], 20, 16, 16)
        self.assertEqual(result['topk'], other['topk'])
        np.testing.assert_array_equal(result['rho'], other['rho'])

    def test_constant_labels_complete_analysis_reports_not_established(self):
        rows = records(30)
        obs = [dict(audio=condition(r, True), silence=condition(r, True)) for r in rows]
        result = analyze.statistics(rows, obs, [10, 20, 30], 20, 8, 8)
        self.assertEqual(result['summary']['scientific_status'], 'NOT_ESTABLISHED')
        self.assertEqual(result['summary']['valid_heads'], 0)
        self.assertEqual(result['topk']['20']['status'], 'UNAVAILABLE')
        self.assertIsNone(result['summary']['validation']['20']['auc'])


class DurableExecution(unittest.TestCase):
    def test_journal_partial_backup_corrupt_complete_and_identity_refusal(self):
        rows = records(); m = manifest(rows)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp); identity = {'protocol': config.protocol()}
            j = storage.Journal(directory, m, identity)
            j.add(condition(rows[0]), condition(rows[0], False))
            with j.path.open('ab') as stream:
                stream.write(b'{"partial":')
            again = storage.Journal(directory, m, identity)
            self.assertEqual(len(again.rows), 1)
            self.assertEqual(next(directory.glob('*.partial-*.bin')).read_bytes(), b'{"partial":')
            with self.assertRaisesRegex(ValueError, 'identity'):
                storage.Journal(directory, m, {'different': True})
            with j.path.open('ab') as stream:
                stream.write(b'{"bad":1}\n')
            with self.assertRaisesRegex(ValueError, 'bad complete row'):
                storage.Journal(directory, m, identity)

    def test_actual_extract_resume_and_cpu_analysis_with_explicit_model_gpu_fixtures(self):
        rows = records(40); m = manifest(rows); calls = []
        audit = dict(checkpoint_sha256='fixture', text_config={'id2label': {0: 'a'}},
                     whisper_config={}, feature_extractor_config={}, tokenizer={}, destination_dtype='bfloat16')
        env = dict(checks=[], torch_cuda_build='fixture')
        class Engine:
            def prefix(self, r, silence=False):
                calls.append((r['index'], silence))
                if r['index'] == 3 and failing[0]:
                    failing[0] = False
                    raise RuntimeError('injected interruption')
                return dict(prefix=torch.zeros(1, r['readout']+1, 960, dtype=torch.bfloat16),
                            mask=torch.ones(1, r['readout']+1), waveform={'samples': 480000})
            def controls(self, value):
                return {'fixture': True}
            def measure(self, r, value):
                return condition(r, r['index'] % 3 == 0)
        failing = [True]
        with tempfile.TemporaryDirectory() as tmp:
            a = args(Path(tmp)); a.output_dir.mkdir(parents=True)
            a.dataset_dir.mkdir(parents=True)
            for path in {r['audio']['path'] for r in rows}:
                (a.dataset_dir/path).write_bytes(b'explicit process fixture audio')
            binding = admission.identity(m, audit, env)
            storage.claim(a.output_dir, binding)
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
                stack.enter_context(patch.object(extract, 'gpu', return_value={'name': 'fixture'}))
                stack.enter_context(patch.object(admission, 'check_environment', return_value=env))
                stack.enter_context(patch.object(prepare, 'ensure', return_value=m))
                stack.enter_context(patch.object(runtime, 'construct', return_value=(Engine(), audit)))
                stack.enter_context(patch.object(torch.cuda, 'max_memory_allocated', return_value=0))
                with self.assertRaisesRegex(RuntimeError, 'injected interruption'):
                    extract.run(a)
                self.assertEqual(len(storage.Journal(a.output_dir, m, binding).rows), 3)
                calls.clear()
                self.assertEqual(extract.run(a), 0)
                self.assertTrue(all(i >= 3 for i, _ in calls))
                self.assertEqual(len(calls), 2*(40-3))
                calls.clear()
                self.assertEqual(extract.run(a), 0)
                self.assertEqual(calls, [])
                summary = storage.read(a.output_dir/'analysis_report.json')
                self.assertEqual(summary['status'], 'ANALYSIS_COMPLETE')
                dest = Path(summary['analysis_dir'])
                self.assertTrue((dest/'head_scores.csv').is_file())
                self.assertEqual(len((dest/'layer_ranking.csv').read_text().splitlines()), 33)
                self.assertEqual(len((dest/'layer_ranking_all_k.csv').read_text().splitlines()), 97)
                self.assertEqual(len(list(dest.glob('*.png'))), 3)
                # CPU-only reanalysis cannot load runtime or source assets.
                with patch.object(runtime, 'construct', side_effect=AssertionError('CPU analysis loaded model')):
                    self.assertEqual(analyze.run(a)['rows'], 40)
                child_env = os.environ.copy()
                child_env['PYTHONPATH'] = os.pathsep.join(str(p) for p in sys.path if p)
                code = ('import sys; from samsone356m_adqa_audio_specialist_heads import analyze,arguments; '
                        'a=arguments.parse(sys.argv[1:]); analyze.run(a); '
                        'assert "torch" not in sys.modules; print("CPU_ONLY_NO_TORCH")')
                child = subprocess.run([sys.executable, '-B', '-c', code, *arguments.forwarded(a)],
                                       capture_output=True, text=True, env=child_env)
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertIn('CPU_ONLY_NO_TORCH', child.stdout)

    def test_cpu_admission_failure_zero_vc_and_success_single_vc_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp); a = args(folder)
            argv = arguments.forwarded(a)
            with patch.object(admission, 'check', side_effect=ValueError('blocked inputs')), patch.object(submit.subprocess, 'run') as vc:
                self.assertEqual(submit.main(argv), 1); vc.assert_not_called()
            rows = records(); m = manifest(rows)
            ready = dict(status='READY_FOR_GPU', binding={'fixture': True})
            completed = subprocess.CompletedProcess([], 0, 'mock submitted', '')
            with patch.object(admission, 'check', return_value=(ready, m)), patch.object(submit.subprocess, 'run', return_value=completed) as vc:
                self.assertEqual(submit.main(argv), 0)
                self.assertEqual(vc.call_count, 1)
                command = vc.call_args.args[0]
                self.assertEqual(command[:2], ['vc', 'submit'])
                self.assertEqual(command[command.index('-g')+1], '1')
                self.assertEqual(command[command.index('-m')+1], '32G')
            with patch.object(admission, 'check', side_effect=AssertionError('preview used assets')):
                self.assertEqual(submit.main(argv+['--check-args']), 0)

    def test_actual_bash_entry_preview_and_help_for_all_modes(self):
        bash = Path('C:/Program Files/Git/bin/bash.exe')
        if not bash.exists():
            import shutil
            bash = Path(shutil.which('bash'))
        with tempfile.TemporaryDirectory(prefix='specialist bash ') as tmp:
            folder = Path(tmp); (folder/'etc/profile.d').mkdir(parents=True)
            executable = sys.executable.replace('\\', '/')
            (folder/'etc/profile.d/conda.sh').write_text(
                'conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'
                f'python() {{ "{executable}" "$@"; }}\n', encoding='utf-8')
            env = os.environ.copy(); env['RSMOL_CONDA_BASE'] = folder.as_posix()
            env.pop('SAMSONE_CONDA_ENV', None)
            entry = common.ROOT/('run_'+config.NAME+'_3090.sh')
            completed = subprocess.run([str(bash), str(entry), '--check-args'], capture_output=True, text=True, env=env)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            value = json.loads(completed.stdout)
            self.assertEqual(value['protocol']['parameters'], 'bfloat16')
            self.assertIsNone(value['protocol']['extra_instruction'])
            self.assertNotIn('torchrun', value['vc_args'][-1])
            self.assertTrue(value['arguments']['metadata_json'].endswith('eval.jsonl'))
            self.assertNotIn('evaluation_script', value['arguments'])
            self.assertIn('data/ADQA', value['arguments']['dataset_dir'].replace('\\', '/'))
            for mode in ('submit', 'prepare', 'extract', 'analyze'):
                help_result = subprocess.run([str(bash), str(config.PACKAGE/'run.sh'), mode, '--help'],
                                             capture_output=True, text=True, env=env)
                self.assertEqual(help_result.returncode, 0, help_result.stderr)
                self.assertIn('--output-dir', help_result.stdout)

    def test_isolated_source_runtime_storage_and_core_math_preserved(self):
        import ast
        parent = common.ROOT/'samsone356m_mmar_audio_specialist_heads'
        for name in ('runtime.py', 'storage.py', 'admission.py'):
            self.assertEqual((config.PACKAGE/name).read_text(encoding='utf-8'),
                             (parent/name).read_text(encoding='utf-8'))
        def functions(path):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.FunctionDef)}
        before, after = functions(parent/'analyze.py'), functions(config.PACKAGE/'analyze.py')
        for name in ('correlation', 'top', 'listening', 'auc', 'groups', 'sample_indices', 'interval', 'describe'):
            self.assertEqual(before[name], after[name])
        self.assertEqual(functions(parent/'prepare.py')['prompt'], functions(config.PACKAGE/'prepare.py')['prompt'])


if __name__ == '__main__':
    unittest.main()
