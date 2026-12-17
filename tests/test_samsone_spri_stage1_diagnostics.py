"""Independent branch reference, native inference parity and exact initialization drift."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from samsone_stage1 import common
common.offline(); common.vendor()
from samsone_spri_stage1 import contract
from samsone_spri_stage1_eval import runtime
from samsone_spri_stage1_diagnostics import metrics, run
from test_samsone_spri_stage1_eval import instance, actual_payload
from test_samsone_spri_stage1 import tiny_bundle, tokenizer_files


class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_actual_branches_against_independent_all_expert_dense_reference(self):
        obj = instance(); lm = obj.model.text_model.model
        x = torch.randn(1, 59, 16); mask = torch.ones(1, 59, dtype=torch.long)
        with runtime.MaskBridge(lm), torch.inference_mode():
            plain = lm(inputs_embeds=x, attention_mask=mask, use_cache=False).logits
        captured = []
        moe = lm.model.layers[5].mlp
        hook = moe.register_forward_pre_hook(lambda m, a: captured.append(a[0].detach().clone()))
        observer = metrics.BranchObserver(lm)
        try:
            with runtime.MaskBridge(lm), observer, torch.inference_mode():
                seen = lm(inputs_embeds=x, attention_mask=mask, use_cache=False).logits
        finally:
            hook.remove()
        torch.testing.assert_close(plain, seen, rtol=0, atol=0)
        h = captured[0].squeeze(0)
        def mlp(module):
            return torch.nn.functional.linear(torch.nn.functional.silu(torch.nn.functional.linear(h, module.gate_proj.weight))*
                                              torch.nn.functional.linear(h, module.up_proj.weight), module.down_proj.weight)
        z = torch.nn.functional.linear(h, moe.router.weight)
        selected = z.topk(2, dim=-1).indices
        selected_weights = z.gather(1, selected).softmax(-1)
        all_weights = torch.zeros_like(z).scatter(1, selected, selected_weights)
        residual = sum(mlp(expert)*all_weights[:, e, None] for e, expert in enumerate(moe.experts))
        shared = mlp(moe.shared_experts)
        result = observer.report()['L6']['scopes']
        self.assertAlmostEqual(result['all']['routed_over_shared_fro'], float(residual.double().norm()/shared.double().norm()), places=6)
        self.assertAlmostEqual(result['all']['router_logit_spread']['mean'], float((z.max(-1).values-z.min(-1).values).double().mean()), places=6)
        self.assertEqual(result['audio']['tokens'], 50); self.assertEqual(result['sep']['tokens'], 2)
        self.assertEqual(result['prompt']['tokens'], 7); self.assertEqual(result['answer_prediction']['tokens'], 1)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_incremental_scopes_and_exception_cleanup(self):
        obj = instance(); lm = obj.model.text_model.model
        observer = metrics.BranchObserver(lm); past = None
        with runtime.MaskBridge(lm), observer, torch.inference_mode():
            for i in range(3):
                out = lm(inputs_embeds=torch.randn(1, 55 if i == 0 else 1, 16),
                         attention_mask=torch.ones(1, 55+i, dtype=torch.long), past_key_values=past, use_cache=True)
                past = out.past_key_values
        for value in observer.report().values():
            self.assertEqual(value['forward_calls'], 3)
            self.assertEqual(value['scopes']['all']['tokens'], 57)
            self.assertEqual(value['scopes']['decode_input']['tokens'], 2)
            self.assertEqual(value['scopes']['answer_prediction']['tokens'], 3)
        with self.assertRaisesRegex(RuntimeError, 'forced error'):
            with runtime.MaskBridge(lm), metrics.BranchObserver(lm), torch.inference_mode():
                with patch.object(lm.model.layers[7].mlp.shared_experts, 'forward', side_effect=RuntimeError('forced error')):
                    lm(inputs_embeds=torch.ones(1, 55, 16), attention_mask=torch.ones(1, 55, dtype=torch.long), use_cache=False)
        self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in obj.model.modules()))

    def test_zero_shared_norm_is_explicit_and_entropy_is_full_softmax(self):
        stat = metrics.Statistics()
        stat.add(torch.ones(2, 3), torch.zeros(2, 3), torch.zeros(2, 4), torch.tensor([[0, 1], [0, 1]]))
        value = stat.report()
        self.assertIsNone(value['routed_over_shared_fro'])
        self.assertEqual(value['near_zero_shared_tokens'], 2)
        self.assertEqual(value['routed_over_shared_per_token']['count'], 0)
        self.assertAlmostEqual(value['router_entropy']['mean'], __import__('math').log(4))
        self.assertEqual(value['assignment_share'], [.5, .5, 0., 0.])
        self.assertEqual(value['token_selection_rate'], [1., 1., 0., 0.])

    def test_drift_uses_actual_small_residual_initialization_not_dense_down(self):
        obj = instance(trained=False)
        original = {'audio_lm.'+k:v.detach().clone() for k, v in obj.model.state_dict().items()}
        changed = copy.deepcopy(original)
        for name in changed:
            if metrics.WEIGHT.fullmatch(name):
                changed[name].add_(.01)
        value = metrics.weight_drift(changed, original)
        self.assertEqual(len(value['matrices']), 320)
        item = next(x for x in value['matrices'] if x['role'] == 'routed_down_proj')
        a, b = changed[item['name']].double(), original[item['name']].double()
        self.assertAlmostEqual(item['relative_l2'], float((a-b).norm()/b.norm()), places=12)
        for role, aggregate in value['aggregate'].items():
            rows = [x for x in value['matrices'] if x['role'] == role]
            expected = (sum(x['delta_l2']**2 for x in rows)/sum(x['initial_l2']**2 for x in rows))**.5
            self.assertAlmostEqual(aggregate['relative_l2'], expected, places=10)

    def test_native_teacher_forcing_answer_scopes_and_no_parameter_change(self):
        import soundfile as sf
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); text = folder/'text'; tokenizer_files(text)
            wrapped, obj, _ = tiny_bundle(text); wrapped.eval()
            obj.device = torch.device('cpu')
            audio = folder/'test.wav'; sf.write(audio, torch.zeros(1600).numpy(), 16000)
            row = dict(sample_key='diagnostic:1', source_dataset='reasonaqa_oneaudio',
                       input='What sound? a) car b) train', answer='b) train', resolved_path=str(audio))
            args = run.parse(['--text-model-dir', str(text), '--device', 'cpu'])
            before = {n:v.clone() for n,v in obj.model.state_dict().items()}
            observer = metrics.BranchObserver(obj.model.text_model.model)
            result = run.teacher_forced(obj, row, args, observer)
            self.assertTrue(result['observer_logit_parity'])
            for value in observer.report().values():
                self.assertEqual(value['scopes']['answer_prediction']['tokens'], result['answer_tokens'])
                self.assertEqual(value['scopes']['answer_input']['tokens'], result['answer_tokens'])
            self.assertTrue(all(torch.equal(v, before[n]) for n,v in obj.model.state_dict().items()))

    def test_mmau_execution_native_generation_and_summary_with_encoded_audio(self):
        import soundfile as sf
        from samsone_stage1 import dataset
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); audio = folder/'test.wav'
            sf.write(audio, torch.sin(torch.arange(800)/31).numpy(), 8000)
            obj = instance()
            with torch.no_grad():
                obj.model.text_model.model.get_input_embeddings().weight.zero_()  # greedy EOS
            saved = actual_payload(obj)
            obj.model.eval().requires_grad_(False)
            obj.model.text_model.model.config.use_cache = True
            checkpoint = folder/'formal/checkpoints/model--step-11543.ckpt'
            checkpoint.parent.mkdir(parents=True); torch.save(saved, checkpoint)
            samples = [dict(id=str(i), row_index=i, prompt='What? a) car b) train',
                            audio={'path':str(audio)}, audio_source_sha256=common.file_sha(audio)) for i in range(2)]
            args = run.parse(['--checkpoint', str(checkpoint), '--skip-weight-drift', '--device', 'cpu',
                              '--dataset', 'mmau', '--samples', '2', '--output-dir', str(folder/'output')])
            before = {n:v.clone() for n,v in obj.model.state_dict().items()}
            with patch.object(runtime, 'construct', return_value=(obj, {'fixture':True})), patch.object(dataset, 'select', return_value=samples):
                with contextlib.redirect_stdout(io.StringIO()):
                    report = run.execute(args)
            self.assertEqual(report['status'], 'PASS', report)
            self.assertEqual(report['samples_completed'], 2)
            self.assertEqual(report['device'], 'cpu')
            self.assertEqual(report['execution'], 'local_cpu')
            self.assertFalse(report['scheduler_submission'])
            self.assertFalse(report['staging_run'])
            rows = [json.loads(x) for x in (args.output_dir/'samples.jsonl').read_text().splitlines()]
            self.assertTrue(all(x['generation']['generated_token_ids'] == [0] for x in rows))
            self.assertTrue(all(x['observer_generation_parity'] for x in rows))
            summary = json.loads((args.output_dir/'activation_summary.json').read_text())
            self.assertEqual(summary['mmau']['L6']['all']['tokens'], 2*rows[0]['layers']['L6']['scopes']['all']['tokens'])
            self.assertTrue(all(torch.equal(v, before[n]) for n,v in obj.model.state_dict().items()))

    def test_weights_only_execution_exact_artifact_and_mismatch_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); artifact = folder/'initial'; artifact.mkdir()
            obj = instance(trained=False); saved = actual_payload(obj)
            torch.save({'state_dict': saved['state_dict']}, artifact/'model.pt')
            from samsone_spri_stage1_data_prepare.io_utils import identity
            seal = contract.seal_json(artifact/'initialization.json', dict(status='PASS',
                binding={'dense_checkpoint': {'sha256':'fixture_initial_sha'}}, model=identity(artifact/'model.pt')))
            saved['contract']['moe_initialization_seal'] = seal['seal_sha256']
            saved['contract_sha256'] = contract.digest(saved['contract'])
            checkpoint = folder/'formal/checkpoints/model--step-11543.ckpt'; checkpoint.parent.mkdir(parents=True)
            torch.save(saved, checkpoint)
            (folder/'formal/attempt-1.json').write_text(json.dumps(dict(contract=saved['contract'], moe_initialization=str(artifact))))
            args = run.parse(['--checkpoint', str(checkpoint), '--weights-only', '--device', 'cpu', '--output-dir', str(folder/'diagnostic')])
            with patch.object(runtime, 'construct', side_effect=AssertionError('no inference model in weights-only')):
                report = run.execute(args)
            self.assertEqual(report['status'], 'PASS', report)
            self.assertEqual(report['weight_drift']['matrices'], 320)
            self.assertFalse((args.output_dir/'samples.jsonl').exists())
            self.assertTrue(all(x['relative_l2'] == 0 for x in report['weight_drift']['aggregate'].values()))
            saved['contract']['moe_initialization_seal'] = 'wrong'
            saved['contract_sha256'] = contract.digest(saved['contract']); torch.save(saved, checkpoint)
            args.moe_initialization = artifact; args.output_dir = folder/'rejected'
            report = run.execute(args)
            self.assertEqual(report['status'], 'FAILED')
            self.assertIn('exact initialization', report['error'])

    def test_selection_and_preview_do_not_load_audio_or_submit(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); data = folder/'data'; data.mkdir()
            seal = contract.seal_json(data/'manifest.json', dict(status='PASS'))
            views = ('reasonaqa_mcq', 'reasonaqa_yes_no', 'reasonaqa_open_qa', 'reasonaqa_caption')
            rows = [dict(view=v, source='reasonaqa_oneaudio', resolved_path='/missing/not-read.wav') for v in views for _ in range(3)]
            (data/'train.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
            args = run.parse(['--data-dir', str(data), '--samples', '8'])
            selected = run.reasonaqa_rows(args, seal['seal_sha256'])
            self.assertEqual(len(selected), 8)
            self.assertEqual([sum(x['view'] == v for _,x in selected) for v in views], [2]*4)
            with patch.object(run, 'execute', side_effect=AssertionError('no model')), patch('subprocess.run', side_effect=AssertionError('no submit')):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(run.main(['--submit', '--check-args']), 0)
                preview = json.loads(output.getvalue())
                self.assertIsNone(preview['vc_args'])
                self.assertEqual(preview['arguments']['device'], 'cpu')
                self.assertEqual(preview['execution'], 'local_cpu')
                self.assertFalse(preview['scheduler_submission'])
                self.assertFalse(preview['staging_run'])

    def test_legacy_submit_and_default_execute_locally_on_cpu(self):
        for argv in ([], ['--submit'], ['--submit', '--weights-only'], ['--cpu-threads', '2']):
            with patch.object(run, 'execute', return_value={'status':'PASS'}) as execute, patch('subprocess.run', side_effect=AssertionError('no scheduler')):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(run.main(argv), 0)
                args = execute.call_args.args[0]
                self.assertEqual(args.device, 'cpu')
                self.assertEqual(args.cpu_threads, 2 if '--cpu-threads' in argv else 4)
        self.assertFalse(hasattr(run, 'submit_command'))


if __name__ == '__main__':
    unittest.main()
