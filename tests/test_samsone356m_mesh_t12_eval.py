"""Offline tiny32/Whisper/WAV and full eight-task fixtures; no production assets."""
import contextlib
import copy
import importlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import types
import unittest
import weakref
from unittest.mock import patch
import torch
from torch import nn
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_mesh_t12_eval import registry, arguments, runtime, data, storage, benchmark, scoring, submit, preflight, summarize
import test_samsone356m_eval as native_tests
import test_samsone356m_stage2_mmau_pro_mcq_eval as pro_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT = Path(__file__).resolve().parents[1]
NAME = 'samsone356m_mesh_t12_eval'
T2, T1 = tuple(registry.MODELS)


class ToyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, 384))
        self.bias = nn.Parameter(torch.zeros(384))
        self.self_attn = nn.Identity()
        self.self_attn.dropout = self.dropout = self.activation_dropout = 0.

    def forward(self, value):
        return value+.1*torch.tanh(value*self.weight+self.bias)


class ToyWhisper(WhisperEncoder):
    """Explicit routine fixture; a separate test exercises actual WhisperTiny."""
    def __init__(self):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(ToyBlock() for _ in range(4))
        self.layer_norm = nn.LayerNorm(384)
        self.config = types.SimpleNamespace()
        self.dropout = self.layerdrop = 0.
        self.gradient_checkpointing = False

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class EncoderWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ToyWhisper()

    def forward(self, features):
        x = features['input_features']
        raw = x.reshape(x.shape[0], -1).mean(-1)[:, None, None]+torch.arange(1500)[None, :, None]*.001+torch.arange(384)[None, None, :]*.0001
        raw = self.encoder(raw.float())
        return raw, torch.ones(raw.shape[:2])


def native_instance(backend='sdpa', actual_whisper=False):
    from samsone.models.audio.encoders import AudioEncoderWithPooling
    from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
    obj = native_tests.instance(backend)
    obj.model.audio_encoder = AudioEncoderWithPooling(EncoderWrapper(), FixedLengthAudioEmbeddingsPooler())
    if actual_whisper:
        from transformers import WhisperConfig
        obj.model.audio_encoder.encoder.encoder = WhisperEncoder(WhisperConfig(d_model=384, encoder_layers=4,
            encoder_attention_heads=6, encoder_ffn_dim=1536, dropout=0., attention_dropout=0., activation_dropout=0.))
    obj.model.text_model.model.config.max_position_embeddings = 8192
    obj.model.float().eval().requires_grad_(False)
    return obj


def instance(key, backend='sdpa', learned=True):
    obj = native_instance(backend)
    spec = registry.MODELS[key]
    core = importlib.import_module(spec['package']+'.recurrent').install(obj.model.text_model.model)
    if spec['lora']:
        importlib.import_module(spec['package']+'.lora').install(core)
    if learned:
        with torch.no_grad():
            for r in core.routers.values():
                r.weight.normal_(0., .02)
            if spec['lora']:
                for m in core.modules():
                    if hasattr(m, 'lora_B'):
                        m.lora_B.normal_(0., .03)
            else:
                obj.model.audio_encoder.encoder.encoder.layers[3].weight.add_(torch.linspace(-.4, .4, 384))
    lm = obj.model.text_model.model
    lm.config.use_cache = lm.generation_config.use_cache = False
    obj._mesh_t12_eval_model = key
    obj._mesh_t12_encoder_sha256 = runtime.encoder_identity(obj.model)
    obj.model.eval().requires_grad_(False)
    return obj


def payload(key, initial=None):
    obj = instance(key)
    spec = registry.MODELS[key]
    contract, implementation = runtime.training_modules(key)
    cp = importlib.import_module(spec['package']+'.checkpoint')
    optimization = importlib.import_module(spec['package']+'.optimization')
    wrapped = implementation.TrainingModel(obj.model).eval()
    g = contract.geometry(272824)
    opt = optimization.build_optimizer(wrapped, g)
    # One actual tiny update allocates all named Adam states. The4264 header
    # and moment counters below are explicitly synthetic, not4264 updates.
    sum(p.square().mean() for p in wrapped.parameters() if p.requires_grad).backward()
    opt.step(); optimization.set_lrs(opt, 4264, g)
    for item in opt.state.values():
        item['step'].fill_(4264)
    c = dict(recipe=copy.deepcopy(contract.RECIPE), geometry=g, context_limit=8192,
        initialization=initial or dict(bytes=123, sha256=registry.PUBLISHED_SHA256),
        code=registry.CONTRACTS[key]['training_code'], dataset_seal='a'*64)
    saved = cp.payload(wrapped, opt, c, 4264, [cp.rng_state(torch.device('cpu')) for _ in range(8)], implementation.frozen_digest(wrapped))
    cp.validate(saved, wrapped, opt, c, allow_complete=True)
    obj.model.eval().requires_grad_(False)
    return obj, saved


class RestoreChecks:
    key = None

    def test_actual_producer_strict_restore_no_training_or_optimizer(self):
        key = self.key
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            base = folder/'released.ckpt'; base.write_bytes(b'explicit constructor fixture')
            initial = dict(bytes=base.stat().st_size, sha256=common.file_sha(base))
            with patch.object(registry, 'PUBLISHED_SHA256', initial['sha256']):
                _, saved = payload(key, initial)
                saved.pop('optimizer'); saved.pop('random_state_by_rank')
                target = folder/'model--step-4264.ckpt'; torch.save(saved, target)
                a = arguments.parse(['--model', key, '--benchmark', 'mmau', '--checkpoint', str(target), '--initial-checkpoint', str(base)])
                destination = native_instance()
                def original(a, **kw):
                    self.assertEqual(a.checkpoint, base)
                    return destination, dict(original_tests.MODEL, checkpoint_sha256=initial['sha256'])
                implementation = runtime.training_modules(key)[1]
                with patch.object(runtime.native, 'construct', side_effect=original), \
                     patch.object(implementation, 'TrainingModel', side_effect=AssertionError('training wrapper called')), \
                     patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer created')):
                    obj, audit = runtime.construct(a)
                r = audit['s2_restore']; registry.validate_restored(r, key)
                self.assertEqual(r['named_groups'], 8 if key == T2 else 9)
                self.assertEqual(r['schema_version'], registry.MODELS[key]['schema'])
                self.assertTrue(all(torch.equal(v, saved['state_dict']['audio_lm.'+n]) for n, v in obj.model.state_dict().items()))
                self.assertTrue(all(not p.requires_grad for p in obj.model.parameters()))
                self.assertTrue(all(not m.training for m in obj.model.modules()))
                self.assertEqual(bool(r['learned_audio_tensors_changed_from_published']), key == T1)
                self.assertEqual(audit['encoder_weight_sha256'], runtime.encoder_identity(obj.model))

    def test_contract_and_state_rejections_before_mutation(self):
        key = self.key; _, saved = payload(key)
        training, _ = runtime.training_modules(key)
        runtime.checkpoint_contract(saved, key)
        for field, value in [('schema_version', 507), ('stage', 'wrong'), ('route', 'wrong'), ('total_step', 2132),
                             ('epochs', 4), ('text_epochs', [3, 4]), ('cursor', [4, 0]), ('autocast', True),
                             ('training_phase', {'phase_id': 2, 'phase_step': 0}), ('scheduler', {})]:
            bad = copy.deepcopy(saved); bad[field] = value
            with self.assertRaises(ValueError, msg=field): runtime.checkpoint_contract(bad, key)
        for field, value in [('code', '0'*64), ('geometry', {}), ('recipe', {}), ('dataset_seal', 'bad'),
                             ('initialization', {'bytes': 123, 'sha256': '0'*64}), ('base_initialization', {})]:
            bad = copy.deepcopy(saved); bad['contract'][field] = value
            bad['contract_sha256'] = training.digest(bad['contract'])
            with self.assertRaises(ValueError, msg=field): runtime.checkpoint_contract(bad, key)
        obj = instance(key, learned=False)
        before = {n: v.clone() for n, v in obj.model.state_dict().items()}
        for kind in ('missing', 'shape', 'nan', 'dtype', 'frozen', 'inventory', 'digest', 'alias'):
            bad = copy.deepcopy(saved); name = 'audio_lm.projector.linear1.weight'
            if kind == 'missing': bad['state_dict'].pop(name)
            elif kind == 'shape': bad['state_dict'][name] = torch.ones(1)
            elif kind == 'nan': bad['state_dict'][name][0, 0] = float('nan')
            elif kind == 'dtype': bad['state_dict'][name] = bad['state_dict'][name].bfloat16()
            elif kind == 'frozen': bad['state_dict']['audio_lm.audio_encoder.encoder.encoder.layer_norm.weight'][0] += 1
            elif kind == 'inventory': bad['optimizer_inventory'][0].pop()
            elif kind == 'digest': bad['frozen_sha256'] = 'wrong'
            else: bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0, 0] += 1
            with self.assertRaises(ValueError, msg=kind): runtime.restore_state(obj.model, bad, key)
            self.assertTrue(all(torch.equal(v, obj.model.state_dict()[n]) for n, v in before.items()))
        bad = copy.deepcopy(saved)
        frozen_audio = 'layers.3.weight' if key == T2 else 'layers.0.weight'
        bad['state_dict']['audio_lm.audio_encoder.encoder.encoder.'+frozen_audio][0, 0] += 1
        with self.assertRaises(ValueError): runtime.restore_state(obj.model, bad, key)

    def test_independent_effective_weight_fullprefix_eager_sdpa(self):
        for backend in ('eager', 'sdpa'):
            obj = instance(self.key, backend)
            runtime.audit_architecture(obj.model.text_model.model, self.key)
            for length in (7, 55, 155):
                with torch.inference_mode():
                    result = runtime.full_prefix_reference(obj, torch.randn(1, length, 16), torch.ones(1, length, dtype=torch.long))
                self.assertTrue(result['argmax_equal'])
            if self.key == T2:
                core = obj.model.text_model.model.model
                self.assertTrue(all(not m.active for m in core.modules() if hasattr(m, 'active')))
                self.assertTrue(all(m.lora_B.count_nonzero() for m in core.modules() if hasattr(m, 'lora_B')))


class T2Restore(RestoreChecks, unittest.TestCase): key = T2
class T1Restore(RestoreChecks, unittest.TestCase): key = T1


class Architecture(unittest.TestCase):
    def test_t2_only_second_core_changes_and_exception_cleanup(self):
        obj = instance(T2); lm = obj.model.text_model.model; core = lm.model
        core.audit_mode = True
        x = torch.randn(1, 9, 16); mask = torch.ones(1, 9, dtype=torch.long)
        with torch.inference_mode():
            lm(inputs_embeds=x, attention_mask=mask, use_cache=False)
            before = {n: v.clone() for n, v in core.last_audit.items()}
            for m in core.modules():
                if hasattr(m, 'lora_B'): m.lora_B.add_(.1)
            lm(inputs_embeds=x, attention_mask=mask, use_cache=False)
        for n in ('core0_input', 'core0_output', 'core1_input'):
            self.assertTrue(torch.equal(before[n], core.last_audit[n]), n)
        self.assertFalse(torch.equal(before['core1_output'], core.last_audit['core1_output']))
        projection = core.layers[13].self_attn.q_proj
        old = projection.forward
        def fail(x):
            if projection.active: raise RuntimeError('second pass fixture failure')
            return old(x)
        with patch.object(projection, 'forward', side_effect=fail), self.assertRaises(RuntimeError):
            lm(inputs_embeds=x, attention_mask=mask, use_cache=False)
        self.assertTrue(all(not m.active for m in core.modules() if hasattr(m, 'active')))

    def test_actual_random_whisper_tiny_lastblock_restore_and_encoder_effect(self):
        obj = native_instance(actual_whisper=True); lm = obj.model.text_model.model
        importlib.import_module(registry.MODELS[T1]['package']+'.recurrent').install(lm)
        lm.config.use_cache = False
        evidence = runtime.audit_encoder(obj.model, T1)
        self.assertEqual(evidence['last_block_parameters'], 1774080)
        implementation = runtime.training_modules(T1)[1]
        encoder = obj.model.audio_encoder.encoder.encoder
        frozen = {n: v.clone() for n, v in encoder.state_dict().items() if not n.startswith('layers.3.')}
        with torch.inference_mode():
            x = torch.randn(1, 80, 3000)
            before = encoder(x).last_hidden_state.clone()
            encoder.layers[3].final_layer_norm.weight.mul_(1.2)
            after = encoder(x).last_hidden_state
        self.assertFalse(torch.equal(before, after))
        self.assertTrue(all(torch.equal(v, encoder.state_dict()[n]) for n, v in frozen.items()))
        self.assertTrue(implementation.trainable_name('audio_lm.audio_encoder.encoder.encoder.layers.3.final_layer_norm.weight'))
        self.assertFalse(implementation.trainable_name('audio_lm.audio_encoder.encoder.encoder.layer_norm.weight'))
        # Restore the learned real Whisper through the production evaluator's
        # complete inventory and training-specific frozen predicate.
        training, _ = runtime.training_modules(T1)
        saved = dict(state_dict={'audio_lm.'+n: v.clone() for n, v in obj.model.state_dict().items()})
        saved['frozen_sha256'] = training.digest({n: runtime.tensor_fingerprint(v) for n, v in saved['state_dict'].items() if not implementation.trainable_name(n)})
        groups = {role: [] for role in training.PEAKS}
        for n, p in obj.model.named_parameters():
            full = 'audio_lm.'+n
            if implementation.trainable_name(full):
                groups[implementation.parameter_role(full, p)].append(dict(name=full, shape=list(p.shape), dtype=str(p.dtype)))
        saved['optimizer_inventory'] = list(groups.values())
        target = native_instance(actual_whisper=True)
        importlib.import_module(registry.MODELS[T1]['package']+'.recurrent').install(target.model.text_model.model)
        restored = runtime.restore_state(target.model, saved, T1)
        self.assertTrue(restored['learned_audio_tensors_changed_from_published'])
        with torch.inference_mode(): loaded = target.model.audio_encoder.encoder.encoder(x).last_hidden_state
        self.assertTrue(torch.equal(after, loaded))

    def test_full100_no_cache_growing_prefix_and_context_rejection(self):
        obj = instance(T2); lm = obj.model.text_model.model
        with torch.no_grad():
            for p in lm.parameters(): p.zero_()
            lm.model.norm.weight.fill_(1.)
            lm.get_input_embeddings().weight[3].fill_(1.)
        lengths = []
        hook = lm.register_forward_pre_hook(lambda _m, _v, kw: lengths.append(kw['inputs_embeds'].shape[1]), with_kwargs=True)
        try:
            with torch.inference_mode():
                ids = runtime.greedy_full_prefix(obj, torch.ones(1, 3, 16), torch.ones(1, 3, dtype=torch.long))
            self.assertEqual(ids, [3]*100)
            self.assertEqual(lengths, list(range(3, 103)))
            with self.assertRaises(ValueError): runtime.validate_prefix(obj, torch.ones(1, 8093, 16), torch.ones(1, 8093, dtype=torch.long))
        finally: hook.remove()

    def test_native_audio_single_double_triple_observers_parity_and_hook_cleanup(self):
        import soundfile as sf
        for key in registry.MODELS:
            obj = instance(key)
            # Force EOS so the test exercises production audio/trace once per
            # question, without spending100 tiny decoder iterations on a tie.
            with torch.no_grad(): obj.model.text_model.model.lm_head.weight.zero_()
            with tempfile.TemporaryDirectory() as temp:
                paths = []
                for i in range(3):
                    path = Path(temp)/f'{i}.wav'
                    sf.write(path, torch.stack((torch.sin(torch.arange(8000)/31+i), torch.cos(torch.arange(8000)/27)), 1).numpy(), 8000, subtype='PCM_16')
                    paths.append(path)
                for n in (1, 2, 3):
                    g = runtime.generate(obj, paths[:n], 'WHAT? a) one b) two', verify_reference=True)
                    plain = runtime.generate(obj, paths[:n], 'WHAT? a) one b) two', observers=False)
                    for field in benchmark.PARITY_KEYS: self.assertEqual(g[field], plain[field])
                    self.assertEqual(g['generated_token_ids'], [0])
                    sample = dict(prompt='WHAT? a) one b) two', audio_paths=[str(p) for p in paths[:n]])
                    storage.validate_inputs(g, sample, key, obj._mesh_t12_encoder_sha256)
                    self.assertEqual(g['raw_whisper_output']['shape'], [n, 1500, 384])
            self.assertNotIn('generate', obj.model.text_model.model.__dict__)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))


def pro_fixture(folder, full=True):
    original, changes = pro_tests.fixture(folder, full)
    changes['ROWS'] = {**registry.ROWS, registry.BENCHMARK: changes['ROWS'][registry.BENCHMARK]}
    a = arguments.parse(['--model', T2, '--benchmark', registry.BENCHMARK, '--dataset-dir', str(original.dataset_dir),
        '--evaluation-script', str(original.evaluation_script), '--output-root', str(folder/'outputs')])
    return a, changes


def legacy_fixture(folder, task, root):
    if task == 'adqa':
        adqa_tests.fixture(folder); extra = ['--dataset-dir', str(folder)]
    else:
        original, _ = original_tests.FullEvaluation().fixtures(folder, task)
        extra = ['--dataset-dir', str(folder), '--metadata-json', str(original.metadata_json), '--audio-root', str(original.audio_root),
            '--evaluation-script', str(original.evaluation_script), '--reference-root', str(folder.parent/'reference')]
        if task == 'mmau': extra += ['--parquet', str(original.parquet)]
    return arguments.parse(['--model', T2, '--benchmark', task, '--output-root', str(root), *extra])


def text_audit(_obj, a, catalog):
    prompts = [dict(id=s['id'], prompt_normalized=storage.normalized_prompt(s['prompt']), prompt_token_ids=[7, 8]) for s in catalog]
    return dict(status='PASS', native_prompt_sha256=common.sha(prompts), option_mask_sha256=common.sha(None))


def model_audit(key):
    spec = registry.MODELS[key]
    restored = dict(route=spec['route'], schema_version=spec['schema'], stage=spec['stage'], step=4264, cursor=[2, 0],
        scheduler_recorded=registry.CONTRACTS[key]['scheduler'], geometry=registry.CONTRACTS[key]['geometry'],
        training_code_recorded=registry.CONTRACTS[key]['training_code'], training_dataset_seal_recorded='a'*64,
        published_initialization_verified=True, initial_checkpoint_sha256=registry.PUBLISHED_SHA256,
        optimizer_restored=False, scheduler_restored=False, rng_restored=False, training_cursor_restored=False,
        **registry.source_fields(key, dict(bytes=123, sha256=registry.PUBLISHED_SHA256)), **registry.training_fields(key))
    return dict(original_tests.MODEL, checkpoint_sha256=common.sha(key), s2_restore=restored, encoder_weight_sha256=common.sha(key+'encoder'))


@contextlib.contextmanager
def admitted(a, generator):
    stack = contextlib.ExitStack()
    if a.benchmark in ('mmau', 'mmar'):
        from samsone_stage1.dataset import helpers
        mmau, mmar = helpers()
        stack.enter_context(patch.object(mmau if a.benchmark == 'mmau' else mmar,
            'audit_mmau_v051525' if a.benchmark == 'mmau' else 'audit_mmar_artifacts', return_value={'status': 'PASS', 'fixture': True}))
    stack.enter_context(patch.object(runtime, 'validate_gpu', return_value={'fixture': 'CPU worker'}))
    stack.enter_context(patch.object(benchmark.environment, 'check', return_value=original_tests.ENV))
    stack.enter_context(patch.object(runtime, 'construct', return_value=(types.SimpleNamespace(key=a.model), model_audit(a.model))))
    stack.enter_context(patch.object(runtime, 'audit_inputs', new=text_audit))
    stack.enter_context(patch.object(runtime, 'generate', side_effect=generator))
    original_run = subprocess.run
    def child(*values, **kw):
        kw.setdefault('env', dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
        return original_run(*values, **kw)
    stack.enter_context(patch.object(subprocess, 'run', side_effect=child))
    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
    with stack: yield


def generator(catalog, task, calls, interrupt=None):
    by_prompt = {s['prompt']: s for s in catalog}
    def generate(obj, paths, prompt, **kw):
        sample = by_prompt[prompt]; i = sample['row_index']
        if interrupt is not None and i == interrupt: raise RuntimeError('explicit interruption')
        calls.append(i)
        adapted = sample if task == registry.BENCHMARK else dict(sample, audio_paths=['fixture'], audio=[dict(channels=2)])
        value = pro_tests.generated(adapted, kw.get('verify_reference', False))
        key = obj.key; n = len(adapted['audio_paths'])
        value.update(model_variant=key, checkpoint_step=4264, model_policy_sha256=registry.policy_sha(key),
            encoder_weight_sha256=model_audit(key)['encoder_weight_sha256'], raw_encoder_calls=1, projector_calls=1,
            raw_whisper_output=dict(shape=[n, 1500, 384], dtype='torch.float32', sha256=common.sha(key+'raw')),
            native50_output=dict(shape=[n, 50, 384], dtype='torch.float32', sha256=common.sha(key+'native50')),
            projector_output=dict(shape=[n, 50, 16], dtype='torch.float32', sha256=common.sha(key+'P1')),
            lora_trace=dict(off=105, on=105, restored_inactive=True) if key == T2 else None)
        # Model-derived prefix and encoder hashes deliberately differ. Shared
        # input features remain identical for paired summary validation.
        value['prefix']['sha256'] = common.sha(key+'prefix')
        if kw.get('sample') != sample: raise AssertionError('original structured sample missing')
        if task == 'adqa': value['generated_text'] = adqa_tests.raw_generation(prompt)['generated_text']
        elif task in ('mmau', 'mmar'): value['generated_text'] = original_tests.generation(prompt)['generated_text']
        return value
    return generate


class Workflow(unittest.TestCase):
    def test_eight_full19184_results_scores_resume_and_cpu_summaries(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); root = folder/'results'
            pro, changes = pro_fixture(folder/'pro')
            with patch.multiple(registry, **changes):
                for task in registry.ROWS:
                    a = copy.copy(pro) if task == registry.BENCHMARK else legacy_fixture(folder/task/'data', task, root)
                    a.output_root = root
                    for key in registry.MODELS:
                        a.model = key; a.step = 4264; a.checkpoint = registry.checkpoint(key).absolute(); a.output_dir = registry.output(key, task, root)
                        with admitted(a, None):
                            if task in ('mmau', 'mmar') and not a.reference_dir.exists(): parent_tests.reference_artifacts(a, a.reference_dir)
                            _, _, catalog = data.prepare(a)
                        calls = []
                        with admitted(a, generator(catalog, task, calls)): report = benchmark.run(a)
                        self.assertEqual(report['status'], 'PASS', report)
                        self.assertEqual(report['rows_completed'], registry.ROWS[task])
                        self.assertEqual(len(calls), registry.ROWS[task]+(3 if task == registry.BENCHMARK else 1))
                        self.assertAlmostEqual(report['scoring']['total_accuracy_percent' if task in ('mmau', 'mmar') else 'accuracy_percent'], 60. if task == 'adqa' else 25.)
                        raw = (a.output_dir/'raw_generations.jsonl').read_bytes()
                        with admitted(a, lambda *x, **kw: self.fail('completed run regenerated')): again = benchmark.run(a)
                        self.assertEqual(again['status'], 'PASS', again)
                        self.assertEqual(again['rows_reused'], registry.ROWS[task])
                        self.assertEqual(raw, (a.output_dir/'raw_generations.jsonl').read_bytes())
                        self.assertEqual(scoring.read_completed(a.output_dir)[0]['model'], key)
                for key in registry.MODELS:
                    self.assertEqual(summarize.collect(root, key)['complete_tasks_verified'], 4)
                combined = summarize.collect(root)
                self.assertEqual(combined['complete_tasks_verified'], 8)
                self.assertTrue(combined['paired_inputs_verified'])
                self.assertFalse(combined['learned_encoder_outputs_compared_for_equality'])
                script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv.pop(1))
from samsone356m_mesh_t12_eval import registry
registry.EXPECTED_SEAL=sys.argv.pop(1)
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval import registry as parent
parent.EXPECTED_SEAL=registry.EXPECTED_SEAL
module=sys.argv.pop(1);runpy.run_module(module,run_name='__main__')
'''
                for module, argv in [('score', ['--source-output-dir', str(registry.output(T2, 'adqa', root))]),
                                     ('score', ['--source-output-dir', str(registry.output(T1, registry.BENCHMARK, root))]),
                                     ('summarize', ['all', '--output-root', str(root)])]:
                    child = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', script, str(common.ROOT), registry.EXPECTED_SEAL, NAME+'.'+module, *argv], capture_output=True, text=True, encoding='utf-8')
                    self.assertEqual(child.returncode, 0, child.stderr)
                directory = registry.output(T1, 'adqa', root)
                path = directory/'run_config.json'; good = json.loads(path.read_text())
                for field, value in [('model', T2), ('training_seed', 999), ('encoder_weight_sha256', '0'*64)]:
                    bad = copy.deepcopy(good); bad[field] = value; common.write_json(path, bad)
                    with self.assertRaises(ValueError): scoring.read_completed(directory)
                common.write_json(path, good)
                # Legitimate learned encoder differences pass above; changing
                # a paired input feature must still be caught by the summary.
                path = directory/'raw_generations.jsonl'; original = path.read_bytes()
                lines = original.splitlines(); row = json.loads(lines[0])
                row['generation']['audio'][0]['features']['input_features']['sha256'] = '0'*64
                row['record_sha256'] = common.sha({k: v for k, v in row.items() if k != 'record_sha256'})
                lines[0] = json.dumps(row).encode(); path.write_bytes(b'\n'.join(lines)+b'\n')
                with self.assertRaisesRegex(ValueError, 'processed waveform/acoustic input'): summarize.collect(root)
                path.write_bytes(original)

    def test_interruption_tail_backup_cross_model_and_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            a, changes = pro_fixture(Path(temp), full=False)
            with patch.multiple(registry, **changes):
                with admitted(a, None): _, _, catalog = data.prepare(a)
                with admitted(a, generator(catalog, a.benchmark, [], interrupt=2)): first = benchmark.run(a)
                self.assertEqual(first['rows_completed'], 2)
                with (a.output_dir/'raw_generations.jsonl').open('ab') as f: f.write(b'{"partial":')
                with admitted(a, generator(catalog, a.benchmark, [])): last = benchmark.run(a)
                self.assertEqual(last['status'], 'PASS', last); self.assertEqual(last['rows_reused'], 2)
                self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))), 1)
                raw = (a.output_dir/'raw_generations.jsonl').read_bytes()
                b = copy.copy(a); b.model = T1; b.checkpoint = registry.checkpoint(T1)
                with admitted(b, generator(catalog, b.benchmark, [])): rejected = benchmark.run(b)
                self.assertEqual(rejected['failed_phase'], 'claim_output')
                self.assertEqual(raw, (a.output_dir/'raw_generations.jsonl').read_bytes())
                for binding in arguments.BINDINGS:
                    b = copy.copy(a); setattr(b, 'expected_'+binding+'_sha256', 'wrong')
                    with admitted(b, None): bad = benchmark.run(b)
                    self.assertEqual(bad['status'], 'FAILED'); self.assertIn('changed since CPU', bad['error'])


class Entries(unittest.TestCase):
    def test_eight_exact_routes_resources_and_argument_roundtrip(self):
        jobs = submit.planned(submit.parse_args(['all', '--check-args']))
        self.assertEqual(len(jobs), 8)
        self.assertEqual(len({j.checkpoint for j in jobs}), 2)
        self.assertEqual(len({j.output_dir for j in jobs}), 8)
        self.assertEqual([registry.MODELS[k]['schema'] for k in registry.MODELS], [510, 509])
        for job in jobs:
            cmd = submit.command(job, 'fixture')
            back = arguments.parse(shlex.split(cmd[-1])[3:])
            self.assertEqual((back.model, back.benchmark, back.checkpoint, back.output_dir), (job.model, job.benchmark, job.checkpoint, job.output_dir))
            self.assertEqual(cmd[cmd.index('-g')+1], '1'); self.assertEqual(cmd[cmd.index('-p')+1], 'pdgpu-3090')
        for key in registry.MODELS: self.assertEqual(len(submit.planned(submit.parse_args([key, '--check-args']))), 4)
        for key in registry.ROWS: self.assertEqual(len(submit.planned(submit.parse_args([key, '--check-args']))), 2)
        for key in registry.TARGETS: self.assertEqual(len(submit.planned(submit.parse_args([key, '--check-args']))), 1)

    def test_sequential_cpu_release_before_mock_vc_and_failure_isolation(self):
        for scenario in ('pass', 'cpu_only', 'first_model_fail', 'all_fail', 'pro_fail', 'vc_fail', 'prompt_mismatch'):
            with tempfile.TemporaryDirectory() as temp:
                refs, loads, prepared, calls = [], [], [], []
                class Model: pass
                def load(job):
                    loads.append(job.model)
                    if scenario == 'all_fail' or scenario == 'first_model_fail' and job.model == T2: raise ValueError('fixture model failure')
                    obj = Model(); obj.key = job.model; refs.append(weakref.ref(obj))
                    return obj, dict(model=dict(checkpoint_sha256=job.model))
                def prepare(job):
                    prepared.append(job.benchmark)
                    if scenario == 'pro_fail' and job.benchmark == registry.BENCHMARK: raise ValueError('fixture dataset failure')
                    assets = {'task': job.benchmark}
                    return [], dict(catalog_sha256=job.benchmark, assets_sha256=common.sha(assets)), []
                def audit(obj, job, catalog):
                    return dict(native_prompt_sha256='mismatch' if scenario == 'prompt_mismatch' and obj.key == T1 else 'tokens', option_mask_sha256='none')
                def vc(cmd, **kw):
                    self.assertTrue(all(ref() is None for ref in refs)); calls.append(cmd)
                    return types.SimpleNamespace(returncode=int(scenario == 'vc_fail' and len(calls) == 1), stdout='fixture', stderr='')
                with patch.object(preflight, 'load', side_effect=load), patch.object(data, 'prepare', side_effect=prepare), \
                     patch.object(data, 'assets', new=lambda j: {'task': j.benchmark}), patch.object(runtime, 'audit_inputs', new=audit), \
                     patch.object(submit.subprocess, 'run', side_effect=vc), contextlib.redirect_stdout(io.StringIO()):
                    status = submit.main(['all', '--report', str(Path(temp)/'submission.json'), *(['--preflight-only'] if scenario == 'cpu_only' else [])])
                self.assertEqual(loads, list(registry.MODELS))
                self.assertEqual(len(calls), {'pass': 8, 'cpu_only': 0, 'first_model_fail': 4, 'all_fail': 0, 'pro_fail': 6, 'vc_fail': 8, 'prompt_mismatch': 4}[scenario])
                self.assertEqual(status, 0 if scenario in ('pass', 'cpu_only') else 1)
                if scenario != 'all_fail': self.assertEqual(len(prepared), 4)

    def test_stdlib_preview_actual_bash_and_gpu_isolation(self):
        script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('torch','transformers','torchaudio','soundfile','numpy','pyarrow'):raise AssertionError(name)
sys.meta_path.insert(0,Block());sys.path.insert(0,sys.argv[1]);sys.argv=['submit','all','--check-args']
runpy.run_module('samsone356m_mesh_t12_eval.submit',run_name='__main__')
'''
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', script, str(common.ROOT)], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr); self.assertEqual(len(child.stdout.splitlines()), 8)
        with tempfile.TemporaryDirectory(prefix='t12 space ') as temp:
            folder = Path(temp); (folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+f'python() {{ "{sys.executable.replace(chr(92), chr(47))}" "$@"; }}\n')
            env = {**os.environ, 'RSMOL_CONDA_BASE': folder.as_posix(), 'MSYS_NO_PATHCONV': '1', 'PYTHONPATH': os.pathsep.join(sys.path)}
            bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
            child = subprocess.run([bash, str(common.ROOT/f'run_{NAME}_3090.sh'), 'all', '--check-args'], env=env, capture_output=True, text=True)
            self.assertEqual(child.returncode, 0, child.stderr); self.assertEqual(len(child.stdout.splitlines()), 8)
        for variables, want in [({}, None), ({'NVIDIA_VISIBLE_DEVICES': 'GPU-host'}, None), ({'GPU_DEVICE_ORDINAL': '2'}, '2'),
                                ({'CUDA_VISIBLE_DEVICES': 'GPU-explicit', 'GPU_DEVICE_ORDINAL': '2'}, 'GPU-explicit')]:
            with patch.object(os, 'environ', dict(variables)):
                runtime.bind_gpu_environment(); self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), want)
        for available, count in ((False, 0), (True, 2)):
            with patch.object(torch.cuda, 'is_available', return_value=available), patch.object(torch.cuda, 'device_count', return_value=count), self.assertRaises(RuntimeError): runtime.validate_gpu()
