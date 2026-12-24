"""Regression: real PyArrow1000/native reader with mixed file/encoded inputs.

All data are synthetic. The published-metadata audit is explicitly mocked;
the actual parquet reader, metadata join, source preference and bytes adapter
are exercised. No production checkpoint or GPU inference is performed.
"""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid
import wave

ROOT = Path(__file__).resolve().parents[1]
FALLBACK = Path(os.environ.get('SAMSONE_TEST_BRIDGE', r'C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge'))
BRIDGE = ROOT if (ROOT/'code/RSmol/samsone_stage1').is_dir() else FALLBACK
sys.path[:0] = [str(ROOT/'code/RSmol'), str(BRIDGE/'code/RSmol')]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import pyarrow as pa
import pyarrow.parquet as pq
from samsone_stage1 import common
from samsone_eval import data as official
from samsone356m_mmau_internal_analysis import data, preflight, worker, config


def pcm_bytes(index):
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(int(index+1).to_bytes(2, 'little', signed=True)*(80+index))
    return stream.getvalue()


def fixture_root(name):
    base = Path(os.environ.get('SAMSONE_TEST_ARTIFACTS', str(ROOT/'_test_artifacts')))
    path = base/(name+'_'+uuid.uuid4().hex)
    path.mkdir(parents=True)
    return path


def inspect_wav(path):
    with wave.open(str(path), 'rb') as handle:
        frames, rate, channels = handle.getnframes(), handle.getframerate(), handle.getnchannels()
    return dict(source_frames=frames, source_rate=rate, source_channels=channels,
        encoded_bytes=path.stat().st_size, encoded_sha256=common.file_sha(path),
        valid_samples=min((frames*16000+rate-1)//rate, 480000))


def fixture_catalog():
    root = fixture_root('MMAU_SYNTHETIC')
    dataset = root/'dataset'
    audio_root = dataset/'test-mini-audios'
    audio_root.mkdir(parents=True)
    (audio_root/'q0.wav').write_bytes(pcm_bytes(80))
    nested = dataset/'corpus'
    nested.mkdir()
    (nested/'fallback.wav').write_bytes(pcm_bytes(81))
    records, parquet = [], []
    for i in range(1000):
        sound = i % 40
        task = ('sound', 'music', 'speech')[sound % 3]
        record = dict(id='q'+str(i), question='Which sound?', choices=['one', 'two', 'three', 'four'],
                      answer='two', task=task, difficulty='easy', url='https://example.invalid/clip/'+str(sound))
        records.append(record)
        payload = dict(bytes=pcm_bytes(sound), path='missing-name.wav')
        if i == 1:
            payload = dict(bytes=None, path='corpus/fallback.wav')
        parquet.append(dict(id=record['id'], instruction=record['question'], choices=record['choices'],
                            answer=record['answer'], context=dict(audio=payload)))
    metadata = dataset/'mmau-test-mini.json'
    metadata.write_text(json.dumps(records), encoding='utf-8')
    file = dataset/'test_mini.parquet'
    pq.write_table(pa.Table.from_pylist(parquet), file)
    args = SimpleNamespace(benchmark='mmau', dataset_dir=dataset, audio_root=audio_root,
        parquet=file, metadata_json=metadata, evaluation_script=dataset/'evaluation.py',
        output_root=root/'outputs', audio_plan_json=None)
    return args, records


class EmbeddedAudio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args, cls.records = fixture_catalog()
        cls.dataset_files = {p.relative_to(cls.args.dataset_dir).as_posix(): common.file_sha(p)
                             for p in cls.args.dataset_dir.rglob('*') if p.is_file()}
        with patch.object(official, 'official', return_value=(cls.records, dict(status='SYNTHETIC_METADATA_AUDIT'))):
            cls.rows, cls.audit = data.catalog(cls.args)

    def test_1000_physical_rows_and_native_source_preference(self):
        self.assertEqual(pq.ParquetFile(self.args.parquet).metadata.num_rows, 1000)
        self.assertEqual(len(self.rows), 1000)
        self.assertEqual(self.audit['audio_source_counts'], dict(file=2, embedded_encoded_bytes=998))
        first, second, third = self.rows[:3]
        self.assertEqual(first['audio_payload_source'], 'official_id_wav')
        self.assertEqual(first['audio_path_scope'], 'audio_root')
        self.assertEqual(first['encoded_sha256'], hashlib.sha256(pcm_bytes(80)).hexdigest())
        self.assertEqual(second['audio_path_scope'], 'dataset_dir')
        self.assertEqual(second['encoded_sha256'], hashlib.sha256(pcm_bytes(81)).hexdigest())
        self.assertEqual(third['audio_source_kind'], 'embedded_encoded_bytes')
        self.assertEqual(third['audio_path_scope'], 'output_input_cache')
        self.assertEqual(third['gold_slot'], 1)
        self.assertEqual(third['prompt'], 'Which sound? a) one b) two c) three d) four')

    def test_bytes_unchanged_cache_reused_and_dataset_read_only(self):
        row = self.rows[2]
        path = data.audio_path(self.args, row)
        self.assertEqual(path.read_bytes(), pcm_bytes(2))
        self.assertTrue(path.is_relative_to((self.args.output_root/'_input_audio').resolve()))
        self.assertEqual(inspect_wav(path)['valid_samples'], 164)
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        with patch.object(official, 'official', return_value=(self.records, dict(status='SYNTHETIC_METADATA_AUDIT'))):
            rows, audit = data.catalog(self.args)
        self.assertEqual(rows, self.rows)
        self.assertEqual(audit['audio_source_counts'], self.audit['audio_source_counts'])
        self.assertEqual((path.stat().st_size, path.stat().st_mtime_ns), stamp)
        actual = {p.relative_to(self.args.dataset_dir).as_posix(): common.file_sha(p)
                  for p in self.args.dataset_dir.rglob('*') if p.is_file()}
        self.assertEqual(actual, self.dataset_files)
        self.assertFalse((self.args.audio_root/'q2.wav').exists())
        # Duplicate encoded sources use one cache path while retaining both IDs.
        self.assertEqual(data.audio_path(self.args, self.rows[2]), data.audio_path(self.args, self.rows[42]))

    def test_plan_paths_work_for_correct_silence_and_donor(self):
        from samsone356m_mesh_second_loop import frontend as original
        # Local model-test environment lacks SoundFile. Real WAV header reads
        # via stdlib are used only for this test; production uses original sf.
        with patch.object(original, 'inspect_audio', side_effect=inspect_wav):
            plan = data.prepare_plan(self.args, self.rows)
        self.assertEqual(len(plan), 1000)
        data.verify_mmau_plan(self.rows, plan)
        for i in (0, 1, 2, 42, 999):
            for index in (i, plan[i]['donor_row']):
                self.assertEqual(common.file_sha(data.audio_path(self.args, self.rows[index])), plan[index]['encoded_sha256'])
                self.assertEqual(inspect_wav(data.audio_path(self.args, self.rows[index]))['valid_samples'], plan[index]['valid_samples'])
            self.assertEqual(plan[i]['source_fold'], plan[plan[i]['donor_row']]['source_fold'])
        self.assertGreaterEqual(len(data.components(plan, [p['donor_row'] for p in plan])), 5)

    def test_bad_embedded_identity_empty_payload_and_traversal_rejected(self):
        a = copy.copy(self.args)
        a.output_root = fixture_root('CORRUPTION_ONLY')
        blob = pcm_bytes(0)
        digest = hashlib.sha256(blob).hexdigest()
        sample = dict(audio_source_kind='embedded_encoded_bytes', audio_source_sha256=digest, audio={'bytes': blob})
        source, path = data.stage_audio_source(a, sample)
        path.write_bytes(b'corrupt fixture')
        with self.assertRaisesRegex(ValueError, 'cache corrupt'):
            data.stage_audio_source(a, sample)
        with self.assertRaisesRegex(ValueError, 'content identity'):
            data.stage_audio_source(a, dict(sample, audio={'bytes': b''}))
        with self.assertRaises(ValueError):
            data.audio_path(a, dict(source, audio_relative='../../escape'))
        with self.assertRaises(ValueError):
            data.stage_audio_source(a, dict(sample, audio_source_kind='decoded_array', audio={'array': [1, 2]}))
        with self.assertRaises(ValueError):
            data.embedded_relative('../bad')

    def test_file_source_outside_audio_root_is_kept_exact(self):
        a = copy.copy(self.args)
        external = fixture_root('EXTERNAL_SOURCE')/'actual.data'
        external.write_bytes(pcm_bytes(9))
        sample = dict(audio_source_kind='file', audio_source_sha256=common.file_sha(external),
                      audio={'path': str(external)}, audio_path=str(external))
        source, path = data.stage_audio_source(a, sample)
        self.assertEqual(source['audio_path_scope'], 'external_absolute')
        self.assertEqual(path, external.resolve())
        self.assertEqual(data.audio_path(a, source), external.resolve())

    def test_namespaced_preflight_and_worker_use_fixed_adapter(self):
        from samsone356m_internal_common import data as old, preflight as old_preflight, worker as old_worker
        self.assertIs(preflight.data, data)
        self.assertIs(worker.data, data)
        self.assertIs(worker.preflight, preflight)
        self.assertIs(old_preflight.data, old)
        self.assertIs(old_worker.data, old)
        self.assertIsNot(old, data)

    def test_preflight_seals_fixed_catalog_and_correct_views(self):
        from samsone_stage1 import environment
        from samsone356m_mmau_internal_analysis import runtime_t1 as runtime
        from samsone356m_mesh_second_loop import frontend as original
        a = config.resolve(config.parser().parse_args(['--task', 't1_correct', '--dataset-dir', str(self.args.dataset_dir),
            '--output-root', str(self.args.output_root)]))
        model_audit = dict(checkpoint_sha256='synthetic-final', tokenizer={}, text_config={}, whisper_config={}, feature_extractor_config={})
        description = dict(token_ids=[1], synthetic=True)
        with patch.object(official, 'official', return_value=(self.records, dict(status='SYNTHETIC_METADATA_AUDIT'))), \
                patch.object(environment, 'check', return_value=dict(status='ENVIRONMENT_READY_SYNTHETIC')) as environment_mock:
            # Environment readiness and model construct are isolated test
            # seams. Data still traverses the actual1000-row reader/cache.
            environment_mock.return_value = dict(status='ENVIRONMENT_READY')
            with patch.object(original, 'inspect_audio', side_effect=inspect_wav), \
                    patch.object(runtime, 'construct', return_value=(object(), model_audit)), \
                    patch.object(data, 'describe', return_value=description):
                _, rows, descriptions, queries, views, plan, report = preflight.admission(config, a, device='cpu')
        self.assertEqual(len(rows), 1000)
        self.assertEqual(len(descriptions), 1000)
        self.assertEqual(queries, [])
        self.assertEqual(len(views), 4000)
        self.assertEqual(report['bindings']['catalog'], common.sha(self.rows))
        self.assertEqual(report['bindings']['audio_plan'], common.sha(plan))
        self.assertEqual(report['dataset_audit']['audio_source_counts']['embedded_encoded_bytes'], 998)

    def test_three_audio_workers_read_fixed_paths_and_resume(self):
        # Use real tiny32-layer Llama for actual Baseline decisions, with the
        # exact worker/journal. No checkpoint or audio encoder is substituted
        # into a claimed production result; all outputs remain SMOKE_ONLY.
        import torch
        from torch import nn
        from transformers import LlamaConfig, LlamaForCausalLM
        from samsone356m_mmau_internal_analysis import frontend as shared_frontend, storage
        from samsone356m_mesh_second_loop import frontend as original
        torch.set_num_threads(1)
        torch.manual_seed(1234)
        cfg = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=32, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=64, max_position_embeddings=8192, rms_norm_eps=1e-5,
            use_cache=False, tie_word_embeddings=True)
        cfg._attn_implementation = 'eager'
        lm = LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
        wrapper = nn.Module()
        wrapper.text_model = nn.Module()
        wrapper.text_model.model = lm
        instance = SimpleNamespace(model=wrapper)
        prefix = torch.randn(1, 64, 32)
        mask = torch.ones(1, 64, dtype=torch.long)
        desc = dict(candidate_ids=[1, 2, 3, 4])
        with patch.object(original, 'inspect_audio', side_effect=inspect_wav):
            plan = data.prepare_plan(self.args, self.rows)
        views = [dict(row_index=i, shift=s, order=list(range(s, 4))+list(range(s)), description=common.sha(desc))
                 for i in range(1000) for s in range(4)]
        model = dict(checkpoint_sha256='synthetic-final')
        bound = dict(catalog=common.sha(self.rows), prompts=common.sha([desc]*1000), views=common.sha(views),
                     checkpoint='synthetic-final', assets='synthetic-assets', audio_plan=common.sha(plan), source='synthetic-source')
        admitted = dict(bindings=bound, model=model, dataset_audit=self.audit)
        prepared = (instance, self.rows, [desc]*1000, [], views, plan, admitted)
        observed = []

        class NativeEncodedFixture:
            def __init__(self, *args, **kwargs):
                pass

            def audio(self, path, meta, silence=False):
                observed.append((str(path), silence))
                if common.file_sha(path) != meta['encoded_sha256']:
                    raise ValueError('wrong encoded input')
                header = inspect_wav(path)
                if header['valid_samples'] != meta['valid_samples']:
                    raise ValueError('wrong effective input length')
                return torch.zeros(1, 50, 32), None, dict(silence=silence, valid_samples=meta['valid_samples'],
                    processed_waveform='synthetic', processed_mask='synthetic', features={}, encoder_sha256='synthetic',
                    planned_valid_samples=meta['valid_samples'], audio_length=dict(policy='native_decoded_resampled_mono_crop_mask_v2',
                    header_estimated_valid_samples=meta['valid_samples'], actual_valid_samples=meta['valid_samples'], difference_samples=0))

            def prefix(self, projected, description):
                return prefix, mask

        for audio in ('correct', 'silence', 'donor'):
            a = config.resolve(config.parser().parse_args(['--task', 't1_'+audio, '--dataset-dir', str(self.args.dataset_dir),
                '--output-root', str(self.args.output_root), '--smoke-rows', '3']))
            with patch.object(preflight, 'admission', return_value=prepared), patch.object(shared_frontend, 'Frontend', NativeEncodedFixture), \
                    patch.object(data, 'describe', return_value=desc), patch.object(config, 'source_identity', return_value='synthetic-source'):
                worker.run(config, a, dict(name='NVIDIA GeForce RTX3090_SYNTHETIC_CPU'), device='cpu')
                saved = (a.output_dir/'questions.jsonl').read_bytes()
                worker.run(config, a, dict(name='NVIDIA GeForce RTX3090_SYNTHETIC_CPU'), device='cpu')
                self.assertEqual(saved, (a.output_dir/'questions.jsonl').read_bytes())
            doc = json.loads((a.output_dir/'analysis_report.json').read_text(encoding='utf-8'))
            self.assertEqual(doc['status'], 'SMOKE_PASS')
            self.assertEqual(doc['decisions_completed'], 12)
            questions = [json.loads(line) for line in saved.splitlines()]
            for i, question in enumerate(questions):
                index = plan[i]['donor_row'] if audio == 'donor' else i
                self.assertEqual(question['input_provenance']['audio_source_kind'], self.rows[index]['audio_source_kind'])
                self.assertEqual(question['input_provenance']['encoded_sha256'], self.rows[index]['encoded_sha256'])
                storage.validate(config, question, self.rows[i], a.task, a.output_dir)
        self.assertEqual(len(observed), 9)
        self.assertTrue(any('/_input_audio/' in path.replace('\\', '/') for path, _ in observed))

    def test_all_six_tasks_preview_and_pack_remains_model_free(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT/'code/RSmol'), str(BRIDGE/'code/RSmol'))))
        process = subprocess.run([sys.executable, '-B', '-m', config.NAME+'.submit', 'all', '--check-args'],
                                 env=env, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        value = json.loads(process.stdout)
        self.assertEqual(value['gpu_jobs'], 6)
        self.assertEqual(set(value['tasks']), set(config.TASKS))
        self.assertIn('embedded fallback', value['protocol']['encoded_input'])
        process = subprocess.run([sys.executable, '-B', '-c',
            'import sys; import samsone356m_mmau_internal_analysis.pack; print("torch" in sys.modules)'],
            env=env, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(process.stdout.strip(), 'False')


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EmbeddedAudio))
    report = dict(status='PASS' if result.wasSuccessful() else 'FAILED', tests=result.testsRun,
                  errors=len(result.errors), failures=len(result.failures),
                  synthetic1000_parquet_native_reader=True, source_preference_and_bytes_checked=True,
                  published_metadata_audit_mocked=True, production_checkpoint_loaded=False,
                  production_GPU_run=False, audio_header_test='stdlib WAV; production keeps existing SoundFile')
    evidence = os.environ.get('SAMSONE_TEST_REPORT')
    if evidence:
        Path(evidence).write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
