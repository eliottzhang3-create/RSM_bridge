"""CPU regression: strict final-only T1 restore with source3000 present/absent.

Uses a tiny real32-layer Llama, synthetic source/final checkpoint files and
actual inherited contract/state validators. Only the published model factory
and its fixed published-file identity are fixture seams; no production model
or GPU measurement is claimed.
"""
import copy
import errno
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

ROOT = Path(__file__).resolve().parents[1]
FALLBACK = Path(os.environ.get('SAMSONE_TEST_BRIDGE', r'C:\Xlance\GZ_bridge\Recursive_SALM\RSM_bridge'))
BRIDGE = ROOT if (ROOT/'code/RSmol/samsone_stage1').is_dir() else FALLBACK
sys.path[:0] = [str(ROOT/'code/RSmol'), str(BRIDGE/'code/RSmol')]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM
from samsone_stage1 import common
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_t1_resume3000_original import contract as training, model as implementation
from samsone356m_resume_bodylast_eval import provenance, registry, runtime as inherited_runtime
from samsone356m_mmau_internal_analysis import runtime_t1, lineage, preflight, submit, config

KEY = 't1_resume3000_original'
torch.set_num_threads(1)


def folder():
    base = Path(os.environ.get('SAMSONE_TEST_ARTIFACTS', str(ROOT/'_test_artifacts')))
    path = base/('T1_SYNTHETIC_'+uuid.uuid4().hex)
    path.mkdir(parents=True)
    return path


def instance():
    torch.manual_seed(1234)
    cfg = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=32, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=32, max_position_embeddings=8192, rms_norm_eps=1e-5,
        use_cache=False, tie_word_embeddings=True, attention_dropout=0.)
    cfg._attn_implementation = 'eager'
    lm = LlamaForCausalLM(cfg).float().eval().requires_grad_(False)
    text = nn.Module()
    text.model, text.embedding_layer = lm, lm.get_input_embeddings()
    audio_lm = nn.Module()
    audio_lm.text_model = text
    audio_lm.projector = nn.Sequential(nn.Linear(4, 16), nn.LayerNorm(16))
    audio_lm.audio_encoder = nn.Linear(4, 4)
    audio_lm.sep_token = nn.Parameter(torch.zeros(16))
    audio_lm.float().eval().requires_grad_(False)
    return SimpleNamespace(model=audio_lm)


def checkpoints():
    root = folder()
    initial_path, source_path, final_path = root/'published_fixture.ckpt', root/'source3000_fixture.ckpt', root/'final4264_fixture.ckpt'
    initial_path.write_bytes(b'PUBLISHED_FACTORY_FIXTURE_ONLY')
    published = dict(bytes=initial_path.stat().st_size, sha256=registry.PUBLISHED_SHA256)
    geometry = training.geometry(272824)
    original = instance().model
    state = {k: v.detach().clone() for k, v in original.state_dict().items()}
    frozen = {'audio_lm.'+n: tensor_fingerprint(v) for n, v in state.items() if not implementation.trainable_name('audio_lm.'+n)}
    groups = {name: [] for name in training.PEAKS}
    for name, parameter in original.named_parameters():
        full = 'audio_lm.'+name
        if implementation.trainable_name(full):
            groups[implementation.parameter_role(full, parameter)].append(dict(name=full, shape=list(parameter.shape), dtype=str(parameter.dtype)))
    source_spec = provenance.specification(KEY)
    source_contract = dict(recipe=source_spec['recipe'], code=source_spec['code'], geometry=geometry,
        dataset_seal='a'*64, initialization=published, context_limit=8192)
    source = dict(schema_version=491, route=source_spec['route'], stage=source_spec['stage'], total_step=3000,
        contract=source_contract, contract_sha256=training.digest(source_contract),
        cursor=list(divmod(3000, geometry['steps_per_epoch'])), epochs=2, precision='float32', autocast=False,
        grad_scaler=None, scheduler=dict(completed_updates=3000, next_lrs=training.lrs_at(3000, geometry)),
        optimizer_inventory=list(groups.values()), frozen_sha256=training.digest(frozen),
        fixture_only=True)
    torch.save(source, source_path)
    source_identity = training.identity(source_path)
    epoch, offset = divmod(3000, geometry['steps_per_epoch'])
    history = epoch*geometry['rows']+min(offset*geometry['global_batch_size'], geometry['rows'])
    continuation = dict(source_path=registry.MODELS[KEY]['provenance_checkpoint'], source_identity=source_identity,
        source_schema=491, source_step=3000, source_cursor=[epoch, offset], source_contract_sha256=source['contract_sha256'],
        source_code=source_spec['code'], history_rows=history, remaining_rows=2*geometry['rows']-history,
        remaining_updates=geometry['total_steps']-3000, option_order_after_source='original',
        state='full model/four named Adam groups/nextLR/per-rank RNG/cursor retained')
    contract = dict(recipe=training.RECIPE, code='b'*64, geometry=geometry, dataset_seal='a'*64,
        initialization=published, context_limit=8192, continuation=continuation)
    trained = {n: v+.002 if implementation.trainable_name('audio_lm.'+n) else v for n, v in state.items()}
    spec = registry.MODELS[KEY]
    final = dict(schema_version=499, route=spec['route'], stage=spec['stage'], total_step=4264,
        contract=contract, contract_sha256=training.digest(contract), cursor=[2, 0], epochs=2,
        precision='float32', autocast=False, grad_scaler=None,
        scheduler=dict(completed_updates=4264, next_lrs=training.lrs_at(4264, geometry)),
        optimizer_inventory=list(groups.values()), frozen_sha256=training.digest(frozen),
        state_dict={'audio_lm.'+n: v for n, v in trained.items()})
    torch.save(final, final_path)
    args = SimpleNamespace(model=KEY, checkpoint=final_path, initial_checkpoint=initial_path, provenance_checkpoint=source_path)
    return root, args, published, final


def load(args, published):
    real_identity = training.identity
    def identity(path):
        return published if Path(path) == args.initial_checkpoint else real_identity(path)
    def factory(*args, **kwargs):
        return instance(), dict(checkpoint_sha256=published['sha256'])
    with patch.object(training, 'identity', side_effect=identity), patch.object(runtime_t1.native, 'construct', side_effect=factory):
        return runtime_t1.construct(args, device='cpu', dtype='float32')


class LineageAndReporting(unittest.TestCase):
    def test_existing_source_verification_and_missing_source_restore_exact_same_final(self):
        root, args, published, saved = checkpoints()
        present, paudit = load(args, published)
        p = paudit['s2_restore']['provenance_admission']
        self.assertEqual(p['status'], 'PASS')
        self.assertTrue(p['source_file_verified'])
        moved = args.provenance_checkpoint.with_suffix('.retired_fixture')
        self.assertTrue(moved.resolve().is_relative_to(root.resolve()))
        args.provenance_checkpoint.rename(moved)
        missing, maudit = load(args, published)
        m = maudit['s2_restore']['provenance_admission']
        self.assertEqual(m['status'], 'RECORDED_LINEAGE_VERIFIED_SOURCE_FILE_UNAVAILABLE')
        self.assertTrue(m['recorded_metadata_verified'])
        self.assertFalse(m['source_file_verified'])
        self.assertFalse(m['source_contract_verified'])
        self.assertFalse(m['source_model_restored'])
        self.assertFalse(m['source_training_state_restored'])
        self.assertTrue(maudit['s2_restore']['strict_load'])
        self.assertTrue(maudit['s2_restore']['loaded_values_exact'])
        for name, value in missing.model.state_dict().items():
            self.assertTrue(torch.equal(value, saved['state_dict']['audio_lm.'+name]))
            self.assertTrue(torch.equal(value, present.model.state_dict()[name]))
        prefix = torch.randn(1, 12, 16)
        with torch.inference_mode():
            a = present.model.text_model.model(inputs_embeds=prefix, use_cache=False).logits
            b = missing.model.text_model.model(inputs_embeds=prefix, use_cache=False).logits
        self.assertTrue(torch.equal(a, b))

    def test_missing_source_never_accepts_wrong_final_or_recorded_lineage(self):
        _, args, published, original = checkpoints()
        for kind in ('step', 'lineage', 'dtype', 'frozen', 'inventory'):
            bad = copy.deepcopy(original)
            if kind == 'step':
                bad['total_step'] = 3000
            elif kind == 'lineage':
                bad['contract']['continuation']['source_step'] = 2999
                bad['contract_sha256'] = training.digest(bad['contract'])
            elif kind == 'dtype':
                key = next(k for k in bad['state_dict'] if implementation.trainable_name(k))
                bad['state_dict'][key] = bad['state_dict'][key].half()
            elif kind == 'frozen':
                bad['state_dict']['audio_lm.sep_token'] += 1
            else:
                bad['optimizer_inventory'] = []
            torch.save(bad, args.checkpoint)
            missing = SimpleNamespace(**vars(args))
            missing.provenance_checkpoint = args.provenance_checkpoint.with_name('absent3000.ckpt')
            with self.assertRaises(ValueError, msg=kind):
                load(missing, published)

    def test_existing_wrong_source_is_rejected_and_never_silently_downgraded(self):
        _, args, published, saved = checkpoints()
        with args.provenance_checkpoint.open('ab') as stream:
            stream.write(b'wrong-source')
        with self.assertRaisesRegex(ValueError, 'bytes/SHA differs'):
            lineage.verify_t1(args, saved, published)

    def test_permission_error_and_directory_source_are_not_treated_as_missing(self):
        root, args, published, saved = checkpoints()
        original_stat = Path.stat
        def blocked(path, *a, **kw):
            if path == args.provenance_checkpoint:
                raise PermissionError(errno.EACCES, 'fixture permission denied', str(path))
            return original_stat(path, *a, **kw)
        with patch.object(Path, 'stat', blocked), self.assertRaises(PermissionError):
            lineage.verify_t1(args, saved, published)
        directory = SimpleNamespace(**vars(args))
        directory.provenance_checkpoint = root
        with self.assertRaisesRegex(ValueError, 'not a regular file'):
            lineage.verify_t1(directory, saved, published)

    def test_source_may_not_be_restored_as_the_inference_checkpoint(self):
        _, args, published, _ = checkpoints()
        changed = SimpleNamespace(**vars(args))
        changed.checkpoint = args.provenance_checkpoint
        with self.assertRaises(ValueError):
            load(changed, published)

    def test_cpu_preflight_preserves_stage_missing_filename_and_traceback(self):
        root = folder()
        path = root/'admission.json'
        def broken(*a, **kw):
            return preflight.stage('model_construct', lambda: (_ for _ in ()).throw(
                FileNotFoundError(errno.ENOENT, 'fixture missing', '/missing/final4264.ckpt')))
        with patch.object(preflight, 'admission', side_effect=broken), patch('sys.stdout', new_callable=io.StringIO) as output:
            code = preflight.main(['--task', 't1_correct', '--report', str(path)])
        self.assertEqual(code, 1)
        report = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(report['admission_stage'], 'model_construct')
        self.assertEqual(report['missing_path'], '/missing/final4264.ckpt')
        self.assertIn('/missing/final4264.ckpt', report['traceback'])
        self.assertEqual(json.loads(output.getvalue())['missing_path'], report['missing_path'])

    def test_submit_retains_failed_cpu_report_instead_of_discarding_it(self):
        root = folder()
        path = root/'cpu.json'
        job = config.resolve(config.parser().parse_args(['--task', 't1_correct']))
        failure = dict(status='FAILED', error='fixture', traceback='FULL_TRACEBACK_FIXTURE',
                       missing_path='/missing/file', admission_stage='model_construct')
        def process(*a, **kw):
            common.write_json(path, failure)
            return SimpleNamespace(returncode=1, stdout='fixture stdout', stderr='')
        with patch.object(submit.subprocess, 'run', side_effect=process):
            actual = submit.admit(config, job, path)
        self.assertEqual(actual['traceback'], failure['traceback'])
        self.assertEqual(actual['missing_path'], failure['missing_path'])
        self.assertEqual(actual['returncode'], 1)
        self.assertEqual(actual['admission_report'], str(path))

    def test_only_MMAU_T1_registration_changes(self):
        self.assertEqual(config.MODELS['t1']['runtime'], 'samsone356m_mmau_internal_analysis.runtime_t1')
        self.assertEqual(config.MODELS['mesh']['runtime'], 'samsone356m_mesh_permute_acoustic_eval.runtime')
        self.assertIs(runtime_t1.restore_state, inherited_runtime.restore_state)
        self.assertIs(runtime_t1.checkpoint_contract, inherited_runtime.checkpoint_contract)
        with self.assertRaisesRegex(ValueError, 'only supports exact T1'):
            runtime_t1.construct(SimpleNamespace(model='acoustic_bodylast_qnorm'))


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LineageAndReporting))
    report = dict(status='PASS' if result.wasSuccessful() else 'FAILED', tests=result.testsRun,
                  errors=len(result.errors), failures=len(result.failures), tiny_actual32layer_Llama=True,
                  actual_contract_and_state_validators=True, synthetic_checkpoints_only=True,
                  published_factory_and_published_file_identity_mocked=True, production_checkpoint_or_GPU_loaded=False)
    if os.environ.get('SAMSONE_TEST_REPORT'):
        Path(os.environ['SAMSONE_TEST_REPORT']).write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    raise SystemExit(not result.wasSuccessful())
