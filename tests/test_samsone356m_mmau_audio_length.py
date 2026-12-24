"""Actual native mask and safe legacy-row reuse regressions; synthetic inputs only."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT if (ROOT/'code/RSmol/samsone_stage1').is_dir() else Path(r'C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge')
sys.path[:0] = [str(ROOT/'code/RSmol'), str(BRIDGE/'code/RSmol')]
import torch
from torch import nn
from samsone_stage1 import common, audio
from samsone356m_mmau_internal_analysis import config, frontend, reuse, worker, preflight, storage
from samsone356m_internal_common.engine import record
from test_samsone356m_mmau_pack_diagnostics import header_fixture

torch.set_num_threads(1)
spec = importlib.util.spec_from_file_location('native_waveform_fixture',
    BRIDGE/'code/RSmol/samsone_stage1/vendor/samsone/data/preprocessing/audio/augmentation/wav_augmentations.py')
native_wave = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native_wave)


def folder():
    base = Path(os.environ.get('SAMSONE_TEST_ARTIFACTS', str(ROOT/'_test_artifacts')))
    root = base/('AUDIO_LENGTH_FIXTURE_ONLY_'+uuid.uuid4().hex)
    root.mkdir(parents=True)
    return root


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, features):
        self.calls += 1
        return features['level'][:, None, None].expand(1, 50, 384).contiguous(), torch.ones(1, 50)


class Projector(nn.Module):
    def forward(self, features, mask):
        return features[:, :, :16], mask


def front_fixture():
    root = folder()
    path = root/'encoded.bin'
    path.write_bytes(b'SYNTHETIC_ENCODED_FIXTURE')
    lm = SimpleNamespace(config=SimpleNamespace(hidden_size=16))
    model = SimpleNamespace(audio_encoder=Encoder(), projector=Projector(), text_model=SimpleNamespace(model=lm))
    obj = SimpleNamespace(model=model, to_mono=native_wave.ToMono(), crop_or_pad=native_wave.CropOrPad(480000),
        feature_extractor=lambda wave, mask: dict(level=wave.mean(-1)))
    meta = dict(valid_samples=1002, encoded_sha256=common.file_sha(path), source_frames=1002, source_rate=16000)
    return root, path, obj, meta


def legacy_fixture():
    root, directory, docs = header_fixture()
    cfg, report = docs['run_config.json'], docs['analysis_report.json']
    cfg['protocol'].pop('audio_length')
    cfg['bindings']['source'] = reuse.LEGACY_SOURCE
    cfg['execution'] = dict(smoke_rows=0, torch=str(torch.__version__), transformers='4.54.1', python='3.10.fixture',
        lm_device='cpu', frontend_device='cpu', threads=1, gpu_name='NVIDIA GeForce RTX 3090', torch_cuda=None)
    report.update(status='FAILED', identity_sha256=common.sha(cfg), rows_completed=1, error='synthetic header mismatch')
    docs['model_audit.json']['bindings'] = copy.deepcopy(cfg['bindings'])
    row = docs['input_catalog.json'][0]
    decisions, views = {}, {}
    for shift in range(4):
        order = list(range(shift, 4))+list(range(shift))
        view = dict(row, gold_slot=order.index(row['gold_slot']))
        decisions[f'r{shift:02d}/Baseline'] = record(torch.arange(16).float(), view, dict(candidate_ids=[1, 2, 3, 4]),
                                                   order, 'baseline', range(32), 32)
        views[f'r{shift:02d}'] = dict(order=order, prefix_sha256='MATCHING_PREFIX_'+str(shift),
            description_sha256=common.sha(docs['prompts.json'][0]), audit=dict(validation=dict(native_full=dict(
                fixture_only=True, argmax_equal=True, candidate_argmax_equal=True, max_abs=0., relative_l2=0.))))
    provenance = dict(docs['audio_plan.json'][0], silence=False, input_row=0, target_row=0,
        processed_waveform='ORIGINAL_WAVE', processed_mask='ORIGINAL_MASK', features={}, encoder_sha256='SAME_ENCODER',
        projector_sha256='SAME_PROJECTOR', projected_sha256='SAME_AUDIO50')
    item = dict(row_index=0, id=row['id'], sample_sha256=common.sha(row), audio='correct', decisions=decisions,
                views=views, artifacts=[], input_provenance=provenance)
    item['record_sha256'] = common.sha(item)
    for name, value in docs.items():
        common.write_json(directory/name, value)
    (directory/'questions.jsonl').write_text(json.dumps(item)+'\n', encoding='utf-8', newline='\n')
    admitted = dict(bindings=dict(cfg['bindings'], source='NEW_SOURCE'))
    a = SimpleNamespace(reuse_results_root=root, variant='t1', task='t1_correct')
    return root, directory, docs, item, admitted, a


class ActualLengthAndReuse(unittest.TestCase):
    def test_header_off_by_one_uses_actual_mask_and_silence_matches_it(self):
        root, path, instance, meta = front_fixture()
        front = frontend.Frontend(instance, root, 'SOURCE_FIXTURE')
        raw = torch.full((2, 1001), .125)
        with patch.object(audio, 'load_audio', return_value=raw):
            projected, _, correct = front.audio(path, meta)
            _, _, silent = front.audio(path, meta, silence=True)
            _, _, cached = front.audio(path, meta)
        self.assertEqual(correct['valid_samples'], 1001)
        self.assertEqual(correct['planned_valid_samples'], 1002)
        self.assertEqual(correct['audio_length']['difference_samples'], -1)
        self.assertEqual(silent['valid_samples'], 1001)
        self.assertEqual(correct['processed_mask'], silent['processed_mask'])
        self.assertNotEqual(correct['processed_waveform'], silent['processed_waveform'])
        self.assertTrue(cached['encoder_cache_reused'])
        self.assertEqual(instance.model.audio_encoder.calls, 2)
        self.assertEqual(projected.shape, (1, 50, 16))

    def test_zero_amplitude_is_not_mistaken_for_no_valid_audio_and_long_audio_crops(self):
        root, path, instance, meta = front_fixture()
        front = frontend.Frontend(instance, root, 'SOURCE_FIXTURE')
        with patch.object(audio, 'load_audio', return_value=torch.zeros(1, 4000)):
            _, _, result = front.audio(path, meta)
        self.assertEqual(result['valid_samples'], 4000)
        long_meta = dict(meta, valid_samples=480000)
        with patch.object(audio, 'load_audio', return_value=torch.zeros(2, 490000)):
            _, _, result = front.audio(path, long_meta)
        self.assertEqual(result['valid_samples'], 480000)
        self.assertEqual(result['audio_length']['difference_samples'], 0)

    def test_wrong_encoded_content_and_invalid_mask_still_fail(self):
        root, path, instance, meta = front_fixture()
        front = frontend.Frontend(instance, root, 'SOURCE_FIXTURE')
        with patch.object(audio, 'load_audio', return_value=torch.zeros(1, 1001)), self.assertRaisesRegex(ValueError, 'audio changed'):
            front.audio(path, dict(meta, encoded_sha256='WRONG_CONTENT'))
        instance.crop_or_pad = lambda w, m: (torch.zeros(1, 480000), torch.ones(1, 480000)*.5)
        with patch.object(audio, 'load_audio', return_value=torch.zeros(1, 1001)), self.assertRaisesRegex(ValueError, 'invalid native'):
            front.audio(path, meta)

    def test_legacy_exact_record_reuse_preserves_decisions_views_and_old_files(self):
        root, directory, docs, item, admitted, a = legacy_fixture()
        before = common.file_sha(directory/'questions.jsonl')
        importer = reuse.Importer(config, a, docs['input_catalog.json'], admitted, docs['run_config.json']['execution'])
        provenance = dict(item['input_provenance'], planned_valid_samples=100,
            audio_length=dict(policy='native_decoded_resampled_mono_crop_mask_v2', header_estimated_valid_samples=100,
                              actual_valid_samples=100, difference_samples=0))
        hashes = {n: v['prefix_sha256'] for n, v in item['views'].items()}
        self.assertEqual(importer.eligible(0, provenance, hashes), (True, 'exact_input_and_prefix_match'))
        destination = folder()
        imported = importer.copy(0, provenance, destination)
        journal = storage.Journal(config, destination, docs['input_catalog.json'], 't1_correct')
        journal.append(imported)
        q = journal.rows[0]
        self.assertEqual(q['decisions'], item['decisions'])
        self.assertEqual(q['views'], item['views'])
        self.assertEqual(q['reuse_provenance']['original_record_sha256'], item['record_sha256'])
        self.assertEqual(common.file_sha(directory/'questions.jsonl'), before)

    def test_changed_mask_or_actual_length_or_prefix_never_reuses_old_decision(self):
        _, _, docs, item, admitted, a = legacy_fixture()
        importer = reuse.Importer(config, a, docs['input_catalog.json'], admitted, docs['run_config.json']['execution'])
        hashes = {n: v['prefix_sha256'] for n, v in item['views'].items()}
        for change in (dict(valid_samples=99), dict(processed_mask='NEW_MASK'), dict(projected_sha256='NEW_AUDIO')):
            self.assertFalse(importer.eligible(0, dict(item['input_provenance'], **change), hashes)[0])
        self.assertFalse(importer.eligible(0, item['input_provenance'], dict(hashes, r00='NEW_PREFIX'))[0])
        self.assertFalse(importer.eligible(1, item['input_provenance'], hashes)[0])

    def test_wrong_legacy_model_source_or_environment_rejected(self):
        for change in ('source', 'checkpoint', 'environment'):
            _, directory, docs, _, admitted, a = legacy_fixture()
            if change == 'source':
                docs['run_config.json']['bindings']['source'] = 'UNKNOWN_SOURCE'
                docs['analysis_report.json']['identity_sha256'] = common.sha(docs['run_config.json'])
                common.write_json(directory/'run_config.json', docs['run_config.json'])
                common.write_json(directory/'analysis_report.json', docs['analysis_report.json'])
            elif change == 'checkpoint':
                admitted['bindings']['checkpoint'] = 'WRONG_FINAL'
            execution = dict(docs['run_config.json']['execution'])
            if change == 'environment': execution['torch'] = 'DIFFERENT_TORCH'
            with self.assertRaises(ValueError, msg=change):
                reuse.Importer(config, a, docs['input_catalog.json'], admitted, execution)

    def test_config_retains_legacy_donor_plan_and_requires_separate_new_output(self):
        root, _, _, _, _, _ = legacy_fixture()
        a = config.resolve(config.parser().parse_args(['--task', 't1_correct', '--reuse-results-root', str(root)]))
        self.assertTrue(a.audio_plan_json.is_file())
        self.assertIn('audio_length_v2', str(a.output_root))
        self.assertIn('--reuse-results-root', config.forwarded(a))
        with self.assertRaisesRegex(ValueError, 'must differ'):
            config.resolve(config.parser().parse_args(['--task', 't1_correct', '--reuse-results-root', str(root), '--output-root', str(root)]))

    def test_worker_uses_MMAU_private_mask_frontend_and_validators(self):
        self.assertIs(worker.storage, storage)
        self.assertIs(worker.reuse, reuse)
        self.assertIs(worker.preflight, preflight)
        import inspect
        self.assertIn('from .frontend import Frontend', inspect.getsource(worker.run))

    def test_worker_reuses_old_row_without_Core_then_continues_next_row(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from samsone356m_mesh_mmar_analysis.frontend import tensor_sha
        root, directory, docs, old_item, admitted, _ = legacy_fixture()
        cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=32, num_attention_heads=4,
            num_key_value_heads=2, vocab_size=32, max_position_embeddings=8192, use_cache=False, tie_word_embeddings=True)
        cfg._attn_implementation = 'eager'
        lm = LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
        model = nn.Module()
        model.text_model = nn.Module()
        model.text_model.model = lm
        obj = SimpleNamespace(model=model)
        prefix = torch.zeros(1, 64, 16)
        mask = torch.ones(1, 64, dtype=torch.long)
        desc = dict(candidate_ids=[1, 2, 3, 4])
        description_sha = common.sha(desc)
        descriptions = [desc]*1000
        view_plan = [dict(row_index=i, shift=s, description=description_sha) for i in range(1000) for s in range(4)]
        # Use genuinely matching input/prefix proof for row0; actual model
        # decisions are fixture records, not a production performance result.
        old_cfg = docs['run_config.json']
        old_cfg['execution'].update(torch=str(torch.__version__), python=__import__('platform').python_version(),
                                    torch_cuda=torch.version.cuda)
        for view in old_item['views'].values():
            view['prefix_sha256'] = tensor_sha(prefix)
            view['description_sha256'] = description_sha
        old_item.pop('record_sha256')
        old_item['record_sha256'] = common.sha(old_item)
        (directory/'questions.jsonl').write_text(json.dumps(old_item)+'\n', encoding='utf-8', newline='\n')
        docs['prompts.json'], docs['view_plan.json'] = descriptions, view_plan
        old_cfg['bindings'].update(prompts=common.sha(descriptions), views=common.sha(view_plan))
        docs['model_audit.json']['bindings'] = copy.deepcopy(old_cfg['bindings'])
        docs['analysis_report.json']['identity_sha256'] = common.sha(old_cfg)
        for name, value in docs.items():
            common.write_json(directory/name, value)
        # Legacy source bytes do not need to be valid audio in this workflow
        # fixture because native audio/encoding is an explicit test seam.
        audio_root = root/'audio'
        audio_root.mkdir()
        path = audio_root/'fixture.wav'
        path.write_bytes(b'ACTUAL_ENCODED_FIXTURE')
        for row in docs['input_catalog.json']:
            row['audio_relative'] = 'fixture.wav'
            row['question'] = 'Synthetic question?'
            row['prompt'] = 'Synthetic question? a) a b) b c) c d) d'
        old_item['sample_sha256'] = common.sha(docs['input_catalog.json'][0])
        old_cfg['bindings']['catalog'] = common.sha(docs['input_catalog.json'])
        plan = docs['audio_plan.json']
        for meta in plan:
            meta.update(encoded_sha256=common.file_sha(path), encoded_bytes=path.stat().st_size)
        old_item['input_provenance']['encoded_sha256'] = common.file_sha(path)
        old_item.pop('record_sha256')
        old_item['record_sha256'] = common.sha(old_item)
        (directory/'questions.jsonl').write_text(json.dumps(old_item)+'\n', encoding='utf-8', newline='\n')
        old_cfg['bindings']['audio_plan'] = common.sha(plan)
        docs['model_audit.json']['bindings'] = copy.deepcopy(old_cfg['bindings'])
        docs['analysis_report.json']['identity_sha256'] = common.sha(old_cfg)
        for name, value in docs.items():
            common.write_json(directory/name, value)
        output = root/'v2'
        a = config.resolve(config.parser().parse_args(['--task', 't1_correct', '--reuse-results-root', str(root),
            '--output-root', str(output), '--audio-root', str(audio_root), '--smoke-rows', '2']))
        a.metadata_json = root/'metadata.json'
        a.metadata_json.write_text('SYNTHETIC', encoding='utf-8')
        admitted = dict(bindings=dict(old_cfg['bindings'], source='NEW_FIXTURE_SOURCE'),
                        dataset_audit=dict(metadata_sha256=common.file_sha(a.metadata_json)))
        prepared = (obj, docs['input_catalog.json'], descriptions, [], view_plan, plan, admitted)

        class F:
            def __init__(self, *args, **kwargs): pass
            def audio(self, path, meta, silence=False):
                p = dict(old_item['input_provenance'])
                p.update(silence=False, valid_samples=100, planned_valid_samples=100,
                    audio_length=dict(policy='native_decoded_resampled_mono_crop_mask_v2', header_estimated_valid_samples=100,
                                      actual_valid_samples=100, difference_samples=0))
                return torch.zeros(1, 50, 16), None, p
            def prefix(self, projected, description): return prefix, mask

        core_calls = []
        handles = [layer.register_forward_pre_hook(lambda *args: core_calls.append(1)) for layer in lm.model.layers]
        try:
            with patch.object(preflight, 'admission', return_value=prepared), patch.object(frontend, 'Frontend', F), \
                    patch.object(worker.data, 'describe', return_value=desc), patch.object(config, 'source_identity', return_value='NEW_FIXTURE_SOURCE'):
                worker.run(config, a, dict(name='NVIDIA GeForce RTX 3090'), device='cpu')
                first_calls = len(core_calls)
                worker.run(config, a, dict(name='NVIDIA GeForce RTX 3090'), device='cpu')
                self.assertEqual(len(core_calls), first_calls)
        finally:
            for handle in handles: handle.remove()
        report = json.loads((a.output_dir/'analysis_report.json').read_text(encoding='utf-8'))
        self.assertEqual(report['status'], 'SMOKE_PASS')
        self.assertEqual(report['reused_rows'], 1)
        self.assertEqual(report['decisions_reused'], 4)
        self.assertEqual(first_calls, 160)  # row1:4views+one native32 reference; row0:0.
        questions = [json.loads(line) for line in (a.output_dir/'questions.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(questions[0]['decisions'], old_item['decisions'])


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ActualLengthAndReuse))
    proof = dict(status='PASS' if result.wasSuccessful() else 'FAILED', tests=result.testsRun,
        errors=len(result.errors), failures=len(result.failures), synthetic_audio_and_results_only=True,
        actual_native_ToMono_CropOrPad=True, decoded_resampled_waveform_fixture=True,
        no_production_audio_or_GPU=True)
    if os.environ.get('SAMSONE_TEST_REPORT'):
        Path(os.environ['SAMSONE_TEST_REPORT']).write_text(json.dumps(proof, indent=2)+'\n', encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
