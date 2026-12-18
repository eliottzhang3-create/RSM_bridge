"""Copy relevant regression coverage, then add baseline-specific comparisons separately."""
from pathlib import Path
import ast

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'tests/test_samsone356m_mesh.py').read_text()
tree=ast.parse(source)
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Tests')
methods={n.name:ast.get_source_segment(source,n) for n in cls.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
selected=['setUpClass','setUp','test_microbatch_mean_objective_and_three_curves_not_global_token_ce',
    'test_v4_complete_cot_over500_no_audio_admission_and_real_wav_frontend',
    'test_published_model_only_strict_restore_before_router_install_and_wrong_source_rejection',
    'test_checkpoint_rejects_foreign_schema_bad_moments_and_named_lr',
    'test_longest_probe_exact_model_rng_restore_and_fresh_formal_moments',
    'launch','test_real_two_rank_micro_mean_unequal_target_lengths_and_empty_rank',
    'test_two_epoch_full_trainer_tail_and_mid_epoch_boundary_resume',
    'test_staging_missing_size_raw_bytes_owner_and_source_change',
    'test_launcher_cpu_failure_zero_submit_and_exactly_one_eight_gpu_submit',
    'test_cpu_admission_binds_v4_context_counts_source_and_no_audio',
    'test_gpu_wrapper_failure_reaps_owned_stage_and_returns_training_error']
prefix=source[:source.index('class Tests(')]
prefix=prefix.replace('contract,model,recurrent,data,optimization','contract,model,data,optimization')
prefix=prefix.replace('    recurrent.install(native.text_model.model)\n','')
prefix=prefix.replace('samsone356m_mesh_l14_28x2','samsone356m_nonloop_baseline')
prefix=prefix.replace('samsone356m_mesh','samsone356m_nonloop')
prefix=prefix.replace('loss,_,routes=local_update','loss,_=local_update')
content=prefix+'class Tests(unittest.TestCase):\n'
for name in selected:
    method=methods[name]
    method=method.replace('samsone356m_mesh_l14_28x2','samsone356m_nonloop_baseline').replace('samsone356m_mesh','samsone356m_nonloop')
    method=method.replace('s356-mesh-','s356-nonloop-')
    method=method.replace('loss,_,routes=local_update','loss,_=local_update')
    method=method.replace("self.assertEqual(set(routes),set(contract.ROUTER_INIT_BIAS))\n        for v in routes.values():self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)\n        ",'')
    method=method.replace('self.assertEqual(len(opt.param_groups),5)','self.assertEqual(len(opt.param_groups),4)')
    method=method.replace('before_router_install','native_unchanged')
    method=method.replace('lambda x:x.update(schema_version=432)','lambda x:x.update(schema_version=451)')
    method=method.replace("update(router=3.)","update(lm_decay=3.)")
    method=method.replace("fixture(self.folder,17)","fixture(self.folder,33)").replace('geometry(17,2,2,4)','geometry(33,2,4,4)')
    method=method.replace("report['total_training_rows'],34","report['total_training_rows'],66")
    method=method.replace('physical32 logical47 slots5 routers6 params28830','native_singlepass physical32 logical32 new_params0')
    if name=='setUpClass':content+='    @classmethod\n'
    content+='\n'.join('    '+line if line else '' for line in method.splitlines())+'\n\n'
(ROOT/'tests/test_samsone356m_nonloop.py').write_text(content,encoding='utf-8',newline='\n')
worker=(ROOT/'tests/samsone356m_mesh_cpu_worker.py').read_text()
worker=worker.replace('test_samsone356m_mesh','test_samsone356m_nonloop').replace('samsone356m_mesh_l14_28x2','samsone356m_nonloop_baseline')
worker=worker.replace('loss,_,routing=optimization.optimizer_update','loss,_=optimization.optimizer_update')
start=worker.index('                expected_tokens=sum(')
end=worker.index("        train.collective('independent",start)
worker=worker[:start]+worker[end:]
(ROOT/'tests/samsone356m_nonloop_cpu_worker.py').write_text(worker,encoding='utf-8',newline='\n')
validator=(ROOT/'tests/validate_samsone356m_mesh.py').read_text()
validator=validator.replace('samsone356m_mesh_l14_28x2','samsone356m_nonloop_baseline').replace('samsone356m_mesh','samsone356m_nonloop')
old="scope='Tiny native32/34111 full tokenizer and real WAV; independent MeSH memory/query/output/gradient reference; strict BF16 model-only source restorer with explicit constructor fixture; native labels/causality/all32+six router gradients; production960/2560/15:5 meta inventory; full v4 CoT over500; independent microbatch-mean reference, real two Gloo ranks/GA4/one-row empty-rank tail, mid-epoch and epoch-boundary full model/Adam/RNG resume; probe restoration, staging, actual Bash with conda/vc fixtures.'"
new="scope='Unchanged native32/34111 model, parameter objects and direct-forward identity; common initialization tensors/parameter inventory, per-update LR/WD, geometry/permutations/complete v4 tokens matched to MeSH; full tokenizer and real WAV/CoT over500; strict BF16 model-only restorer with explicit constructor fixture; native labels/causality/all32 gradients; production960/2560/15:5 meta inventory; independent microbatch-mean reference; real two Gloo ranks/micro4/GA4, one-row empty-rank tail, mid-epoch and epoch-boundary full model/Adam/RNG resume; longest-probe restoration; raw staging; actual Bash with conda/vc fixtures.'"
assert old in validator
validator=validator.replace(old,new)
(ROOT/'tests/validate_samsone356m_nonloop.py').write_text(validator,encoding='utf-8',newline='\n')
print('Prepared independent baseline test/worker/validator')
