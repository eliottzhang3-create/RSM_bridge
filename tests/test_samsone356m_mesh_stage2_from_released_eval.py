"""Real small native32/MeSH47 numerics; production checkpoints stay remote."""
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
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone356m_mesh_stage2_from_released_eval import arguments, registry, runtime, benchmark, submit, preflight, data, summarize
from samsone_eval import storage
from samsone356m_adqa_eval import scoring as adqa_score
import test_samsone356m_eval as native_tests
import test_samsone_eval as original_tests
import test_samsone_s2_eval as parent_tests
import test_samsone356m_adqa_eval as adqa_tests

ROOT = Path(__file__).resolve().parents[1]


def instance(model, backend='sdpa'):
    obj = native_tests.instance(backend)
    lm = obj.model.text_model.model
    lm.config.max_position_embeddings = 8192
    lm.config.use_cache = False
    lm.generation_config.use_cache = False
    if model == 'mesh':
        from samsone356m_mesh_l14_28x2_stage2_from_released.recurrent import install
        core = install(lm)
        with torch.no_grad():
            for router in core.routers.values():
                router.weight.normal_(0, .02)
                router.bias.add_(.125)
    obj._mesh_stage2_from_released_eval_model = model
    obj.model.eval().requires_grad_(False)
    return obj


def payload(model, base=None):
    obj = instance(model)
    training, implementation = runtime.training_modules(model)
    wrapped = implementation.TrainingModel(obj.model).eval()
    opt_module = importlib.import_module(registry.MODELS[model]['package']+'.optimization')
    cp = importlib.import_module(registry.MODELS[model]['package']+'.checkpoint')
    g = training.geometry(272824)
    optimizer = opt_module.build_optimizer(wrapped, g)
    # Real tiny FP32 update; final4264 metadata below is explicitly synthetic.
    features = torch.randn(1, 3, 384)
    prefix, mask = obj.model.projector(features, torch.ones(1, 3))
    output = obj.model.text_model.model(inputs_embeds=prefix, attention_mask=mask, use_cache=False)
    output.logits.square().mean().backward()
    optimizer.step()
    opt_module.set_lrs(optimizer, registry.STEP, g)
    for state in optimizer.state.values():
        state['step'].fill_(registry.STEP)
    c = dict(recipe=copy.deepcopy(training.RECIPE), geometry=g, context_limit=8192,
        initialization=base or dict(bytes=123, sha256=registry.PUBLISHED_SHA256),
        dataset_seal='recorded_S2_seal_not_reopened', code='explicit_tiny_final_metadata_fixture')
    saved = cp.payload(wrapped, optimizer, c, registry.STEP,
        [cp.rng_state(torch.device('cpu')) for _ in range(8)], implementation.frozen_digest(wrapped))
    assert cp.validate(saved, wrapped, optimizer, c, allow_complete=True) == registry.STEP
    saved['state_dict'] = {n: v.detach().clone() for n, v in saved['state_dict'].items()}
    return obj, saved


class Restore(unittest.TestCase):
    def test_actual_schema457_producer_full_model_restore_without_optimizer_or_stage1(self):
        for model in registry.MODELS:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                base = folder/'released.ckpt'; base.write_bytes(b'explicit offline released constructor fixture')
                base_id = dict(bytes=base.stat().st_size, sha256=common.file_sha(base))
                with patch.object(registry, 'PUBLISHED_SHA256', base_id['sha256']):
                    trained, saved = payload(model, base_id)
                    # Optimizer/RNG payload need not be present for model-only eval.
                    saved.pop('optimizer'); saved.pop('random_state_by_rank')
                    target = folder/'model--step-4264.ckpt'; torch.save(saved, target)
                    args = arguments.parse(['--model', model, '--benchmark', 'mmar', '--checkpoint', str(target), '--initial-checkpoint', str(base)])
                    destination = native_tests.instance()
                    destination.model.text_model.model.config.max_position_embeddings = 8192
                    calls = []
                    def original(a, **kw):
                        calls.append(a.checkpoint)
                        return destination, dict(original_tests.MODEL, checkpoint_sha256=base_id['sha256'])
                    with patch.object(runtime.native, 'construct', side_effect=original), \
                         patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer must not be constructed')):
                        loaded, audit = runtime.construct(args)
                    self.assertEqual(calls, [base])
                    self.assertEqual(audit['s2_restore']['named_groups'], 5 if model == 'mesh' else 4)
                    self.assertFalse(audit['s2_restore']['stage1_checkpoint_loaded'])
                    self.assertFalse(audit['s2_restore']['optimizer_restored'])
                    self.assertEqual(audit['s2_restore']['schema_version'], 457)
                    self.assertEqual(audit['s2_restore']['stage'], 'MESH_STAGE2_FROM_RELEASED')
                    self.assertEqual(audit['s2_restore']['initialization_kind'], 'published_model_only_skip_project_stage1')
                    self.assertEqual(audit['s2_restore']['initialization_recorded'], base_id)
                    self.assertNotIn('base_initialization', saved['contract'])
                    self.assertNotIn('stage1_initialization_recorded', audit['s2_restore'])
                    self.assertFalse(audit['execution']['use_cache'])
                    self.assertEqual(audit['logical_layers'], 47 if model == 'mesh' else 32)
                    for n, value in loaded.model.state_dict().items():
                        self.assertTrue(torch.equal(value, saved['state_dict']['audio_lm.'+n]), n)
                    self.assertTrue(all(not p.requires_grad for p in loaded.model.parameters()))
                    self.assertTrue(all(not m.training for m in loaded.model.modules()))
                    if model == 'mesh':
                        self.assertTrue(all(r.weight.count_nonzero() for r in loaded.model.text_model.model.model.routers.values()))

    def test_wrong_route_stage_recipe_geometry_and_direct_published_identity_rejected(self):
        for model in registry.MODELS:
            _, good = payload(model)
            runtime.checkpoint_contract(good, model)
            for key, value in [('schema_version', 451), ('schema_version', 452), ('schema_version', 453),
                               ('schema_version', 454), ('schema_version', 455), ('schema_version', 456),
                               ('stage', 'MESH'), ('stage', 'MESH_STAGE2'), ('stage', 'MESH_AGGRESSIVE_STAGE2'),
                               ('route', 'wrong'), ('total_step', 2132), ('cursor', [1, 0]),
                               ('epochs', 3), ('precision', 'bfloat16'), ('autocast', True), ('contract_sha256', 'wrong')]:
                bad = copy.deepcopy(good); bad[key] = value
                with self.assertRaises(ValueError, msg=(model, key)):
                    runtime.checkpoint_contract(bad, model)
            training, _ = runtime.training_modules(model)
            for kind in ('recipe', 'geometry', 'stage1_pair', 'initialization', 'context', 'scheduler', 'peaks', 'router_bias'):
                bad = copy.deepcopy(good)
                if kind == 'recipe': bad['contract']['recipe']['epochs'] = 3
                elif kind == 'geometry': bad['contract']['geometry']['rows'] = 272000
                elif kind == 'stage1_pair': bad['contract']['base_initialization'] = dict(bad['contract']['initialization'])
                elif kind == 'initialization': bad['contract']['initialization']['sha256'] = 'c'*64
                elif kind == 'context': bad['contract']['context_limit'] = 1024
                elif kind == 'peaks': bad['contract']['recipe']['peak_lr_by_role']['router'] = 4e-5
                elif kind == 'router_bias': bad['contract']['recipe']['router_bias_init']['read_final'] = [-1.5,-1.5,4.,2.65,-1.5]
                else: bad['scheduler']['completed_updates'] = 0
                bad['contract_sha256'] = training.digest(bad['contract'])
                with self.assertRaises(ValueError, msg=(model, kind)):
                    runtime.checkpoint_contract(bad, model)

    def test_schema457_contract_rejects_stage1_initialized_routes_and_is_rejected_by_them(self):
        from samsone356m_stage2_compare_eval import runtime as previous
        from test_samsone356m_stage2_compare_eval import payload as original_payload
        from samsone356m_mesh_aggressive_stage2_eval import runtime as aggressive
        from test_samsone356m_mesh_aggressive_stage2_eval import payload as aggressive_payload
        _, saved = payload('mesh')
        runtime.checkpoint_contract(saved, 'mesh')
        training, _ = runtime.training_modules('mesh')
        for module, factory in ((previous, original_payload), (aggressive, aggressive_payload)):
            _, original = factory('mesh')
            module.checkpoint_contract(original, 'mesh')
            with self.assertRaises(ValueError): runtime.checkpoint_contract(original, 'mesh')
            with self.assertRaises(ValueError): module.checkpoint_contract(saved, 'mesh')
            bad = copy.deepcopy(saved)
            bad['contract']['recipe']['initialization'] = original['contract']['recipe']['initialization']
            bad['contract_sha256'] = training.digest(bad['contract'])
            with self.assertRaises(ValueError): runtime.checkpoint_contract(bad, 'mesh')
        self.assertEqual(saved['contract']['initialization']['sha256'], registry.PUBLISHED_SHA256)
        self.assertNotIn('base_initialization', saved['contract'])
        self.assertIn('skip project Stage1', saved['contract']['recipe']['initialization'])

    def test_partial_nonfinite_dtype_frozen_alias_and_named_inventory_rejected(self):
        for model in registry.MODELS:
            _, saved = payload(model)
            target = instance(model).model
            for kind in ('missing', 'extra', 'shape', 'dtype', 'nan', 'frozen', 'alias', 'digest', 'inventory'):
                bad = copy.deepcopy(saved)
                key = 'audio_lm.projector.linear1.weight'
                if kind == 'missing': bad['state_dict'].pop(key)
                elif kind == 'extra': bad['state_dict']['audio_lm.extra'] = torch.ones(1)
                elif kind == 'shape': bad['state_dict'][key] = torch.ones(1)
                elif kind == 'dtype': bad['state_dict'][key] = bad['state_dict'][key].bfloat16()
                elif kind == 'nan': bad['state_dict'][key][0, 0] = float('nan')
                elif kind == 'frozen': bad['state_dict']['audio_lm.sep_token'][0] += 1
                elif kind == 'alias': bad['state_dict']['audio_lm.text_model.model.lm_head.weight'][0, 0] += 1
                elif kind == 'digest': bad['frozen_sha256'] = 'wrong'
                else: bad['optimizer_inventory'][0].pop()
                with self.assertRaises(ValueError, msg=(model, kind)):
                    runtime.restore_state(target, bad, model)


class Numerics(unittest.TestCase):
    def test_independent_reference_two_backends_multiple_prefixes_and_causal_continuation(self):
        for model in registry.MODELS:
            for backend in ('eager', 'sdpa'):
                obj = instance(model, backend)
                for length in (3, 17, 55):
                    prefix = torch.randn(1, length, 16); mask = torch.ones(1, length, dtype=torch.long)
                    with torch.inference_mode():
                        result = runtime.full_prefix_reference(obj, prefix, mask)
                    self.assertEqual(result['status'], 'PASS')
                    self.assertEqual(result['steps'], 3)
                    if model == 'mesh':
                        core = obj.model.text_model.model.model
                        self.assertEqual(core.last_layer_trace, registry.MODELS[model]['schedule'])
                        self.assertEqual(core.last_final_norm_calls, 1)

    def test_public_native_frontend_eos100_parity_parameter_preservation_and_hook_cleanup(self):
        for model in registry.MODELS:
            for eos in (True, False):
                obj = instance(model); lm = obj.model.text_model.model
                with torch.no_grad():
                    for p in lm.parameters(): p.zero_()
                    if not eos:
                        lm.model.norm.weight.fill_(1); lm.get_input_embeddings().weight[3].fill_(1)
                        if model == 'mesh':
                            for layer in lm.model.layers:
                                layer.input_layernorm.weight.fill_(1); layer.post_attention_layernorm.weight.fill_(1)
                before = {n: v.clone() for n, v in obj.model.state_dict().items()}
                objects = {n: id(p) for n, p in obj.model.named_parameters()}
                with tempfile.TemporaryDirectory() as temp:
                    import soundfile as sf
                    path = Path(temp)/'audio.wav'
                    sf.write(path, torch.sin(torch.arange(8000)/31).numpy(), 8000, subtype='PCM_16')
                    observed = runtime.generate(obj, [path], 'WHAT? a) one b) two', verify_reference=True)
                    plain = runtime.generate(obj, [path], 'WHAT? a) one b) two', observers=False)
                self.assertEqual(observed['generated_token_ids'], [0] if eos else [3]*100)
                self.assertEqual(observed['full_prefix_reference']['status'], 'PASS')
                for key in benchmark.PARITY_KEYS: self.assertEqual(observed[key], plain[key])
                self.assertEqual(observed['prompt_normalized'], 'what? a) one b) two answer: ')
                self.assertEqual(observed['audio_encoder_calls'], 1)
                self.assertEqual(observed['checked_forwards'], len(observed['generated_token_ids']))
                self.assertEqual(objects, {n: id(p) for n, p in obj.model.named_parameters()})
                self.assertTrue(all(torch.equal(v, obj.model.state_dict()[n]) for n, v in before.items()))
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_generation_failure_cleanup_and_forbidden_cache_context_masks(self):
        obj = instance('mesh'); lm = obj.model.text_model.model
        with tempfile.TemporaryDirectory() as temp:
            import soundfile as sf
            path = Path(temp)/'audio.wav'; sf.write(path, torch.ones(800).numpy(), 16000)
            with patch.object(lm, 'forward', side_effect=RuntimeError('explicit inference failure')):
                with self.assertRaises(RuntimeError): runtime.generate(obj, [path], 'question')
            self.assertNotIn('generate', lm.__dict__)
            self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))
        prefix = torch.randn(1, 3, 16); mask = torch.ones(1, 3, dtype=torch.long)
        with self.assertRaises(ValueError): runtime.validate_prefix(obj, prefix.half(), mask)
        with self.assertRaises(ValueError): runtime.validate_prefix(obj, prefix, mask*2)
        lm.config.max_position_embeddings = 102
        with self.assertRaises(ValueError): runtime.validate_prefix(obj, prefix, mask)
        lm.config.max_position_embeddings = 8192; lm.config.use_cache = True
        with self.assertRaises(ValueError): runtime.validate_prefix(obj, prefix, mask)

    def test_real_full_bpe_prompts_and_meta_production_960_15_5_inventory(self):
        from samsone356m_eval.model import validate_assets
        from transformers import AutoConfig, LlamaForCausalLM
        from samsone356m_mesh_l14_28x2_stage2_from_released.recurrent import MeshDecoder
        a = arguments.parse(['--model', 'mesh', '--benchmark', 'adqa'])
        audit = validate_assets(a)
        self.assertEqual(audit['text_config']['max_position_embeddings'], 8192)
        config = AutoConfig.from_pretrained(a.text_model_dir, local_files_only=True); config.vocab_size = 34111
        config.use_cache = False
        with torch.device('meta'):
            lm = LlamaForCausalLM(config)
        core = MeshDecoder(lm.model)
        self.assertEqual(len(core.layers), 32)
        self.assertEqual(core.layers[0].self_attn.k_proj.out_features, 320)
        self.assertEqual(sum(p.numel() for p in core.routers.parameters()), 28830)
        for model in registry.MODELS:
            obj = adqa_tests.native_public('original')
            obj.model.text_model.model.config.use_cache = False
            obj.model.text_model.model.config.max_position_embeddings = 8192
            if model == 'mesh':
                from samsone356m_mesh_l14_28x2_stage2_from_released.recurrent import install
                install(obj.model.text_model.model)
            obj._mesh_stage2_from_released_eval_model = model
            catalog = [dict(id=str(i), row_index=i, prompt='Is the sound loud? a) Yes b) No') for i in range(3000)]
            catalog[0]['prompt'] = 'word '*550+'a) Yes b) No'
            result = runtime.audit_inputs(obj, a, catalog)
            self.assertEqual(result['rows'], 3000)
            self.assertFalse(result['gold_used'])
            self.assertFalse(result['truncation'])
            self.assertGreater(result['prompt_width_max'], 500)


class Pipeline(unittest.TestCase):
    def fixture(self, folder, model, task, output_root=None):
        if task == 'adqa':
            records = adqa_tests.fixture(folder)
            extra = ['--dataset-dir', str(folder)]
        else:
            original, records = original_tests.FullEvaluation().fixtures(folder, task)
            extra = ['--dataset-dir', str(folder), '--metadata-json', str(original.metadata_json), '--audio-root', str(original.audio_root),
                     '--evaluation-script', str(original.evaluation_script), '--reference-root', str(folder.parent/'reference')]
            if task == 'mmau': extra += ['--parquet', str(original.parquet)]
        a = arguments.parse(['--model', model, '--benchmark', task, '--output-root', str(output_root or folder.parent/'output'), *extra])
        return a, records

    @contextlib.contextmanager
    def admitted(self, a, generator):
        stack = contextlib.ExitStack()
        if a.benchmark != 'adqa':
            mmau, mmar = common_dataset_helpers()
            stack.enter_context(patch.object(mmau if a.benchmark == 'mmau' else mmar,
                'audit_mmau_v051525' if a.benchmark == 'mmau' else 'audit_mmar_artifacts', return_value={'status': 'PASS', 'fixture': True}))
        spec = registry.MODELS[a.model]
        model_audit = dict(original_tests.MODEL, checkpoint_sha256=str(a.checkpoint),
            s2_restore=dict(step=4264, fixture=True, route=spec['route'], schema_version=spec['schema'], stage=spec['stage'], cursor=[2, 0]))
        stack.enter_context(patch.object(benchmark.environment, 'check', return_value=original_tests.ENV))
        stack.enter_context(patch.object(runtime, 'construct', return_value=(object(), model_audit)))
        stack.enter_context(patch.object(runtime, 'audit_inputs', return_value={'native_prompt_sha256': 'tokens'}))
        stack.enter_context(patch.object(runtime, 'generate', side_effect=generator))
        # Windows deletes an empty environment value during patch.dict restore,
        # corrupting injected GIT_CONFIG_VALUE_0. Pass scorer env only to children.
        original_run = subprocess.run
        def scorer_subprocess(*values, **kw):
            kw.setdefault('env', dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
            return original_run(*values, **kw)
        stack.enter_context(patch.object(data.official_score.subprocess, 'run', side_effect=scorer_subprocess))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        with stack: yield

    def generated(self, task, calls):
        def generate(_m, _p, prompt, **kw):
            calls.append(prompt)
            result = adqa_tests.raw_generation(prompt) if task == 'adqa' else original_tests.generation(prompt)
            if kw.get('verify_reference'): result['full_prefix_reference'] = dict(status='PASS', fixture=True)
            return result
        return generate

    def test_three_full5000_raw_scores_resume_and_single_model_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); root = folder/'output'
            for task in registry.ROWS:
                a, records = self.fixture(folder/task/'data', 'mesh', task, root)
                for model in registry.MODELS:
                    a.model = model; a.checkpoint = registry.checkpoint(model).absolute(); a.output_dir = registry.output(model, task, root)
                    calls = []
                    with self.admitted(a, self.generated(task, calls)):
                        if task != 'adqa' and not a.reference_dir.exists(): parent_tests.reference_artifacts(a, a.reference_dir)
                        report = benchmark.run(a)
                    self.assertEqual(report['status'], 'PASS', report)
                    self.assertEqual(report['rows_completed'], registry.ROWS[task])
                    saved_rows = storage.recover(a.output_dir/'raw_generations.jsonl')
                    self.assertEqual(saved_rows[0]['sample']['id'], records[-1 if task == 'mmau' else 0]['id'])
                    self.assertEqual(len(calls), registry.ROWS[task]+1)
                    self.assertEqual(report['scoring']['accuracy_percent' if task == 'adqa' else 'total_accuracy_percent'], 60. if task == 'adqa' else 25.)
                    if task != 'adqa':
                        comparison = report['dataset_audit']['comparison']
                        self.assertFalse(comparison['generation_execution_equal'])
                        self.assertNotIn('evaluation_settings_equal_except_model', comparison)
                    raw = (a.output_dir/'raw_generations.jsonl').read_bytes()
                    with self.admitted(a, lambda *x, **kw: self.fail('completed run regenerated')):
                        resumed = benchmark.run(a)
                    self.assertEqual(resumed['status'], 'PASS', resumed)
                    self.assertEqual(resumed['rows_reused'], registry.ROWS[task])
                    self.assertEqual(raw, (a.output_dir/'raw_generations.jsonl').read_bytes())
            summary = summarize.collect(root)
            self.assertEqual(len(summary['results']), 3)
            self.assertTrue(summary['complete_benchmarks_verified'])
            self.assertNotIn('mesh_minus_baseline_percentage_points', summary)
            with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(summarize.main(['--output-root', str(root)]), 0)
            self.assertTrue((root/'evaluation_summary.json').is_file())
            self.assertTrue((root/'evaluation_summary.csv').is_file())
            cpu_script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('numpy','torch','transformers','soundfile','torchaudio','pyarrow'):raise RuntimeError('unexpected ML import')
sys.meta_path.insert(0,Block())
sys.path.insert(0,sys.argv.pop(1))
module=sys.argv.pop(1)
runpy.run_module(module,run_name='__main__')
'''
            for module, values in [('score', ['--source-output-dir', str(registry.output('mesh', 'adqa', root))]),
                                   ('summarize', ['--output-root', str(root)])]:
                child = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', cpu_script, str(common.ROOT),
                    'samsone356m_mesh_stage2_from_released_eval.'+module, *values], capture_output=True, text=True)
                self.assertEqual(child.returncode, 0, child.stderr)
                self.assertEqual(json.loads(child.stdout)['status'], 'PASS')
            rp = registry.output('mesh', 'adqa', root)/'evaluation_report.json'
            original = json.loads(rp.read_text()); corrupt = copy.deepcopy(original)
            corrupt['scoring']['accuracy_percent'] = -1
            common.write_json(rp, corrupt)
            with self.assertRaises(ValueError): summarize.collect(root)
            common.write_json(rp, original)
            p = registry.output('mesh', 'adqa', root)/'run_config.json'
            config = json.loads(p.read_text())
            for kind in ('checkpoint', 'source', 'schema', 'aggressive_schema', 'protocol', 'coverage'):
                bad = copy.deepcopy(config)
                if kind == 'checkpoint': bad['checkpoint_sha256'] = 'different'
                elif kind == 'source': bad['source_sha256'] = 'different'
                elif kind == 'schema': bad['s2_restore']['schema_version'] = 454
                elif kind == 'aggressive_schema': bad['s2_restore']['schema_version'] = 456
                elif kind == 'protocol': bad['protocol']['max_new_tokens'] = 200
                else: bad['input_catalog_sha256'] = 'different'
                common.write_json(p, bad)
                with self.assertRaises(ValueError, msg=kind): summarize.collect(root)
            common.write_json(p, config)
            rp.unlink()
            with self.assertRaises(FileNotFoundError): summarize.collect(root)

    def test_partial13_then2987_resume_and_model_checkpoint_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            a, _ = self.fixture(Path(temp)/'data', 'mesh', 'adqa')
            calls = []
            base = self.generated('adqa', calls)
            def interrupt(*values, **kw):
                if len(calls) == 14: raise RuntimeError('explicit interruption after13 durable rows')
                return base(*values, **kw)
            with self.admitted(a, interrupt): first = benchmark.run(a)
            self.assertEqual(first['rows_completed'], 13, first)
            with (a.output_dir/'raw_generations.jsonl').open('ab') as f: f.write(b'{"partial":')
            calls.clear()
            with self.admitted(a, self.generated('adqa', calls)): last = benchmark.run(a)
            self.assertEqual(last['status'], 'PASS', last)
            self.assertEqual(len(calls), 2987)
            self.assertEqual(len(list(a.output_dir.glob('*.partial-*.bin'))), 1)
            bad = copy.copy(a); bad.checkpoint = a.checkpoint.with_name('different.ckpt')
            with self.admitted(bad, lambda *x, **kw: self.fail('wrong model generated')): result = benchmark.run(bad)
            self.assertEqual(result['failed_phase'], 'claim_output')
            for key in arguments.BINDINGS:
                bad = copy.copy(a); setattr(bad, 'expected_'+key+'_sha256', 'changed')
                with self.admitted(bad, None): result = benchmark.run(bad)
                self.assertEqual(result['status'], 'FAILED')
                self.assertIn('changed since CPU', result['error'])

    def test_adqa_v3_unchanged_empty_duplicate_and_music_semantics(self):
        self.assertEqual(adqa_score.parse('D', ['G', 'D', 'E', 'A#'])['choice_indices'], [1])
        self.assertEqual(adqa_score.parse('d)', ['G', 'D', 'E', 'A#'])['choice_indices'], [3])
        self.assertEqual(adqa_score.parse('a)', ['', 'Entered', 'Did not enter'])['reason'], 'empty_choice_slot')
        self.assertEqual(adqa_score.parse('none', ['None', 'None', 'Music'])['choice_indices'], [0, 1])
        self.assertEqual(adqa_score.parse('', ['red', 'blue'])['status'], 'INVALID')


class Entries(unittest.TestCase):
    def test_protocol_and_generation_math_equal_previous_with_independent_target_and_sources(self):
        import inspect
        from samsone356m_stage2_compare_eval import arguments as previous, runtime as previous_runtime, registry as previous_registry, data as previous_data
        from samsone356m_mesh_aggressive_stage2_eval import arguments as aggressive, runtime as aggressive_runtime, data as aggressive_data
        for task in registry.ROWS:
            self.assertEqual(arguments.protocol(task), previous.protocol(task))
            self.assertEqual(arguments.protocol(task), aggressive.protocol(task))
            self.assertNotEqual(registry.output('mesh', task), previous_registry.output('mesh', task))
        for name in ('validate_prefix', 'greedy_full_prefix', 'reference_logits', 'full_prefix_reference', 'generate', 'audit_inputs'):
            text = inspect.getsource(getattr(runtime, name)).replace('_mesh_stage2_from_released_eval_model', '_stage2_eval_model')
            self.assertEqual(text, inspect.getsource(getattr(previous_runtime, name)), name)
            aggressive_text = inspect.getsource(getattr(aggressive_runtime, name)).replace('_mesh_aggressive_stage2_eval_model', '_stage2_eval_model')
            self.assertEqual(text, aggressive_text, name)
        self.assertEqual(Path(data.__file__).read_text(), Path(previous_data.__file__).read_text())
        self.assertEqual(Path(data.__file__).read_text(), Path(aggressive_data.__file__).read_text())
        self.assertEqual(registry.MODELS['mesh']['schema'], 457)
        self.assertEqual(registry.MODELS['mesh']['stage'], 'MESH_STAGE2_FROM_RELEASED')
        self.assertIn('formal_20261220_183725605510456', str(registry.checkpoint()))
        self.assertEqual(tuple(registry.MODELS), ('mesh',))

    def test_exact_three_targets_argument_roundtrip_and_resources(self):
        jobs = submit.planned(submit.parse_args(['all', '--check-args']))
        self.assertEqual([(j.model, j.benchmark) for j in jobs], list(registry.TARGETS.values()))
        self.assertEqual(len({j.output_dir for j in jobs}), 3)
        self.assertEqual(len({j.checkpoint for j in jobs}), 1)
        for j in jobs:
            self.assertEqual(j.step, 4264)
            command = submit.command(j, 'fixture')
            self.assertEqual(command[command.index('-g')+1], '1')
            self.assertEqual(command[command.index('-p')+1], 'pdgpu-3090')
            back = arguments.parse(shlex.split(command[-1])[3:])
            self.assertEqual(back.model, j.model); self.assertEqual(back.checkpoint, j.checkpoint)
            self.assertFalse(arguments.protocol(j.benchmark)['use_cache'])
        self.assertEqual(len(submit.planned(submit.parse_args(['mesh', '--check-args']))), 3)
        self.assertEqual(len(submit.planned(submit.parse_args(['mmar', '--check-args']))), 1)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            submit.parse_args(['all', '--checkpoint', 'ambiguous.ckpt'])

    def test_one_cpu_load_three_catalogs_model_released_and_failure_isolation(self):
        for scenario in ('pass', 'cpu_only', 'model_fail', 'mmar_fail', 'vc_fail'):
            with tempfile.TemporaryDirectory() as temp:
                calls, loads, datasets, refs = [], [], [], []
                class Model: pass
                def load(j):
                    loads.append(j.model)
                    if scenario == 'model_fail': raise ValueError('fixture model failure')
                    obj = Model(); refs.append(weakref.ref(obj))
                    return obj, dict(model=dict(checkpoint_sha256=j.model))
                def prepare(j):
                    datasets.append(j.benchmark)
                    if scenario == 'mmar_fail' and j.benchmark == 'mmar': raise ValueError('fixture dataset failure')
                    assets = {'fixture': j.benchmark}
                    return [], dict(catalog_sha256=j.benchmark, assets_sha256=common.sha(assets)), [{}]
                def vc(cmd, **kw):
                    self.assertTrue(all(r() is None for r in refs), 'vc before model release')
                    calls.append(cmd)
                    return types.SimpleNamespace(returncode=1 if scenario == 'vc_fail' and len(calls) == 1 else 0, stdout='fixture', stderr='')
                with patch.object(preflight, 'load', side_effect=load), patch.object(data, 'prepare', side_effect=prepare), \
                     patch.object(data, 'assets', side_effect=lambda j: {'fixture': j.benchmark}), \
                     patch.object(runtime, 'audit_inputs', new=lambda *x: {'native_prompt_sha256': 'tokens'}), \
                     patch.object(submit.subprocess, 'run', side_effect=vc), contextlib.redirect_stdout(io.StringIO()):
                    result = submit.main(['all', '--report', str(Path(temp)/'submit.json'), *(['--preflight-only'] if scenario == 'cpu_only' else [])])
                self.assertEqual(loads, ['mesh'])
                self.assertEqual(len(calls), dict(pass_=3, cpu_only=0, model_fail=0, mmar_fail=2, vc_fail=3)[scenario if scenario != 'pass' else 'pass_'])
                self.assertEqual(result, 0 if scenario in ('pass', 'cpu_only') else 1)
                self.assertEqual(len(datasets), 0 if scenario == 'model_fail' else 3)

    def test_stdlib_only_preview_and_real_bash_chain(self):
        script = '''import importlib.abc,runpy,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path=None,target=None):
        if name.split('.')[0] in ('numpy','torch','transformers','soundfile','torchaudio','pyarrow'):raise RuntimeError('unexpected ML import')
sys.meta_path.insert(0,Block())
sys.path.insert(0,sys.argv[1])
sys.argv=['submit','all','--check-args','--text-model-dir','/missing_assets']
runpy.run_module('samsone356m_mesh_stage2_from_released_eval.submit',run_name='__main__')
'''
        child = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', script, str(common.ROOT)], capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr); self.assertEqual(len(child.stdout.splitlines()), 3)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); (folder/'etc/profile.d').mkdir(parents=True)
            (folder/'etc/profile.d/conda.sh').write_text('conda() { test "$1" = activate && test "$2" = mellow_c8204d8; }\n'+
                f'python() {{ "{sys.executable.replace(chr(92), chr(47))}" "$@"; }}\n')
            bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
            env = {**os.environ, 'RSMOL_CONDA_BASE': folder.as_posix(), 'MSYS_NO_PATHCONV': '1', 'PYTHONPATH': os.pathsep.join(sys.path)}
            result = subprocess.run([bash, str(common.ROOT/'run_samsone356m_mesh_stage2_from_released_eval_3090.sh'), 'all', '--check-args'],
                                    env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr); self.assertEqual(len(result.stdout.splitlines()), 3)


def common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()
