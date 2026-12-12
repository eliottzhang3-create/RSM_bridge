from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'code/RSmol'
P=ROOT/'tests/test_samsone356m_logitnorm_eval.py'
s=(ROOT/'tests/test_samsone356m_s2_concat_gate_eval.py').read_text()
s=s.replace('samsone356m_s2_concat_gate_eval','samsone356m_logitnorm_eval').replace('samsone356m_s2_l14_25x3_concat_gate','samsone356m_s2_multipass_option_logitnorm')
s=s.replace('benchmark, submit, comparison','benchmark, submit, preflight as eval_preflight, data')
s=s.replace('from test_samsone356m_s2_multipass_option_logitnorm import tiny_bundle, tokenizer_files',
'''from test_samsone356m_multipass_option_logitnorm import tiny_bundle
from test_samsone356m_s2_l14_25x3_concat_gate import tokenizer_files''')
s=s.replace("MODEL='l14_25x3_concat_gate'",'MODEL=registry.KEY')
s=s.replace("def actual_payload(wrapped,init_sha='initial356'):","def actual_payload(wrapped,init_sha=contract.RELEASED_SHA256):")
s=s.replace("initialization={'sha256':init_sha},dataset_seal", "initialization={'sha256':init_sha},execution=dict(kind='formal',smoke_updates=None),dataset_seal")
s=s.replace("'checkpoint_sha256':'initial356'","'checkpoint_sha256':contract.RELEASED_SHA256")
s=s.replace("args=arguments.parse(['--benchmark','mmau','--checkpoint',str(path)])", "initial_path=Path(temp)/'initial.ckpt';initial_path.write_bytes(b'initial checkpoint interface fixture')\n            args=arguments.parse(['--benchmark','mmau','--checkpoint',str(path),'--initial-checkpoint',str(initial_path)])")
s=s.replace("('schema_version',3)","('schema_version',102)")
s=s.replace('test_actual_schema2_serialization','test_actual_schema101_serialization')
start=s.index('class Pipeline(')
end=s.index('class Entries(',start)
pipeline=s[start:end]
pipeline=pipeline.replace("dict(original_tests.MODEL)","{**original_tests.MODEL,'s2_restore':{'fixture':True}}")
pipeline=pipeline.replace("patch.object(benchmark.runtime,'generate',side_effect=generate),", "patch.object(benchmark.runtime,'generate',side_effect=generate),\\\n             patch.object(benchmark.runtime,'audit_inputs',return_value={'native_prompt_sha256':'tokens'}),")
pipeline=pipeline.replace("'compare_original_evaluation'","'validate_complete_dataset'")
s=s[:start]+pipeline
dual=(ROOT/'tests/test_samsone356m_dual_delta_eval.py').read_text()
entries=dual[dual.index('class EntryTests('):dual.index("if __name__=='__main__'")]
entries=entries.replace('samsone356m_dual_delta_eval','samsone356m_logitnorm_eval').replace('eval_3090.sh','eval_4090.sh').replace('pdgpu-3090','pdgpu-4090')
entries=entries.replace('preflight,\'load\'','eval_preflight,\'load\'')
entries=entries.replace('patch.object(preflight,', 'patch.object(eval_preflight,')
entries=entries.replace('with temporary()','with tempfile.TemporaryDirectory()')
entries=entries.replace("            from samsone356m_adqa_eval.arguments import protocol as adqa\n",'')
entries=entries.replace("adqa() if job.benchmark=='adqa' else original()","original()")
entries=entries.replace('len({j.output_dir for j in jobs}),3','len({j.output_dir for j in jobs}),2')
entries=entries.replace("registry.STEP,8526","registry.STEP,12789").replace("formal_20261210_205029166359991","formal_20261212_151349137648162")
entries=entries.replace("else 2 if scenario=='mmar_fail' else 3","else 1 if scenario=='mmar_fail' else 2")
entries=entries.replace('len(child.stdout.splitlines()),3','len(child.stdout.splitlines()),2').replace('len(result.stdout.splitlines()),3','len(result.stdout.splitlines()),2')
s+=entries
mount=dual[dual.index('class MountAliasTests('):dual.index('class EntryTests(')]
mount=mount.replace('fixture=PipelineTests()','fixture=Pipeline()')
mount=mount.replace('with temporary()','with tempfile.TemporaryDirectory()')
mount=mount.replace('PipelineTests().admission(\'mmar\',','Pipeline().admitted(right,',1)
mount=mount.replace('PipelineTests().admission(\'mmar\',','Pipeline().admitted(left,',1)
mount=mount.replace('old_tests.MODEL','original_tests.MODEL').replace('old_tests.generation','original_tests.generation')
mount=mount.replace("        a.benchmark='adqa'\n        adqa={**record,'audio_path':'eval_audios/eval_0371.wav'}\n        self.assertEqual(data.portable_record(a,adqa),adqa)\n",'')
mount=mount.replace('return arguments.parse(values)','return arguments.parse(values)')
# Old fixture returns a,records and uses sibling new_out; wrap for mount tests.
mount=mount.replace("left=fixture.fixture(Path(temp)/'login'/'data',task)","left,_=fixture.fixture(Path(temp)/'login'/'data',task)\n        left.dataset_dir=Path(temp)/'login'/'data'")
s+='''\n\ndef common_dataset_helpers():
    from samsone_stage1.dataset import helpers
    return helpers()
\n'''+mount
P.write_text(s,encoding='utf8',newline='\n')
v=(ROOT/'tests/validate_samsone356m_dual_delta_eval.py').read_text()
v=v.replace('samsone356m_dual_delta_eval','samsone356m_logitnorm_eval').replace('eval_3090.sh','eval_4090.sh')
start=v.index("        scope='")
end=v.index("        production=",start)
v=v[:start]+"        scope='Actual schema101 model-only restoration; small native32/learned gate/56 logical KV vs training T3, public greedy EOS100/full BPE34111/WAV, full MMAU1000 and MMAR1000 official scoring and durable resume fixtures; mount aliases; CPU and vc interfaces explicit fixtures.',\n"+v[end:]
(ROOT/'tests/validate_samsone356m_logitnorm_eval.py').write_text(v,encoding='utf8',newline='\n')
print('Prepared new schema101-specific numerical and full pipeline tests.')
