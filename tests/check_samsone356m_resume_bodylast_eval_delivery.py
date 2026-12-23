"""Stdlib checks for exact schema499/498 requests and current local CPU evidence."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_resume_bodylast_eval import arguments,registry,submit
NAME=registry.PACKAGE.name


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected=arguments.verify_parents()
    evidence_path=ROOT/'audit_reports'/f'{NAME}_validation.json'
    evidence=json.loads(evidence_path.read_text(encoding='utf-8'));latest=evidence['latest']
    assert latest['selected_tests']==[f'test_{NAME}']
    assert latest['status']=='PASS_LOCAL_CPU' and latest['tests']==27 and latest['skipped']==0
    assert latest['source_identity']==arguments.source_identity()
    assert all(sha(ROOT/n)==value for n,value in latest['source_raw_sha256'].items())
    previous=json.loads((registry.PACKAGE/'rm_before.json').read_text(encoding='utf-8'));rm=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(rm[-previous['bytes']:]).hexdigest()==previous['sha256']
    sync=(registry.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(sync)==len(set(sync)) and all((ROOT/n).is_file() for n in sync)
    assert not any('__pycache__' in n or '.hrm_test_runtime' in n or n.endswith(('.ckpt','.wav','.parquet','.zip')) for n in sync)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.returncode,ignored.stdout,ignored.stderr)
    files=[p for p in registry.PACKAGE.iterdir() if p.is_file()]
    files.extend([ROOT/'code/RSmol'/f'run_{NAME}_3090.sh',ROOT/'tests'/f'test_{NAME}.py',ROOT/'tests'/f'validate_{NAME}.py',Path(__file__),evidence_path])
    assert all(p.relative_to(ROOT).as_posix() in sync for p in files)
    for path in files:
        content=path.read_text(encoding='utf-8')
        if path.suffix=='.py':ast.parse(content,feature_version=(3,10))
        assert all(line==line.rstrip() for line in content.splitlines()),path
        assert content.endswith('\n') and not content.endswith('\n\n'),path
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for p in (registry.PACKAGE/'run.sh',ROOT/'code/RSmol'/f'run_{NAME}_3090.sh'):subprocess.run([bash,'-n',str(p)],check=True)
    readme=(registry.PACKAGE/'README.md').read_text(encoding='utf-8')
    blocks=re.findall(r'```bash\n(.*?)```',readme,re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    scopes=['RM.md',f'code/RSmol/{NAME}',f'code/RSmol/run_{NAME}_3090.sh',f'tests/test_{NAME}.py',f'tests/validate_{NAME}.py',f'tests/check_{NAME}_delivery.py',f'audit_reports/{NAME}_validation.json',f'audit_reports/{NAME}_delivery.json']
    subprocess.run(['git','diff','--check','--',*scopes],check=True,cwd=ROOT)
    subprocess.run(['git','diff','--cached','--check','--',*scopes],check=True,cwd=ROOT)
    expected={
        't1_resume3000_original':(499,'T1_RESUME3000_ORIGINAL_S2','samsone356m_t1_resume3000_original_fp32_2epochs_gbs128_s1lr_v1','formal_20261223_170333200377444',32,0,0,0),
        'acoustic_bodylast_qnorm':(498,'MESH_L14_28_ACOUSTIC_BODYLAST_QNORM_DIRECT_S2','samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm_5slot_fp32_2epochs_gbs128_s1lr_v1','formal_20261223_154945359977161',47,5,6,373854),
    }
    assert list(registry.MODELS)==list(expected)
    models={};outputs={}
    for key,(schema,stage,route,run,layers,slots,routers,added) in expected.items():
        spec=registry.MODELS[key]
        assert (spec['schema'],spec['stage'],spec['route'],spec['run'],len(spec['schedule']),spec['slots'],len(spec['routers']),spec['added_parameters'])==(schema,stage,route,run,layers,slots,routers,added)
        assert spec['core']==((13,28) if schema==498 else None) and not spec['output_projection'] and spec['choice_weight']==0.
        assert spec['initialization_kind']==('original498_step214_model_only_new_two_epochs' if schema==498 else 'original491_step3000_full_state_continuation')
        exact='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/'+route+'/'+run+'/formal/checkpoints/model--step-4264.ckpt'
        assert str(registry.checkpoint(key)).replace(chr(92),'/')==exact and exact in readme
        fields=registry.training_fields(key)
        assert fields['training_seed']==fields['evaluation_seed']==1234
        assert fields['training_text_view_policy']['version']==('s2_epoch2_uniform24_v1' if schema==498 else 't1_step3000_original_continuation_v1')
        if schema==498:assert fields['evaluation_query_policy']=='original_prompt_body_last_nonblank_native_bpe_v1'
        assert spec['provenance_checkpoint'] in readme
        assert fields['evaluation_option_order']=='original_benchmark_order'
        destinations={t:str(registry.output(key,t)).replace(chr(92),'/') for t in registry.ROWS}
        outputs.update({key+'-'+t:path for t,path in destinations.items()})
        models[key]=dict(schema=schema,stage=stage,checkpoint=exact,logical_layers=layers,memory_slots=slots,router_count=routers,added_parameters=added,
            acoustic_parameters=345024 if spec['acoustic'] else 0,outputs=destinations,**fields)
    jobs=submit.planned(submit.parse_args(['all','--check-args']))
    assert len(jobs)==8 and len({j.checkpoint for j in jobs})==2 and len(set(outputs.values()))==8
    sequential=[]
    for name in ('T1Restore','AcousticRestore'):
        candidates=[v for v in evidence['validation_runs'] if v['selected_tests']==[f'test_{NAME}.'+name]]
        passed=next(v for v in candidates if v['status']=='PASS_LOCAL_CPU' and v['tests']==3 and v['skipped']==0)
        sequential.append({k:passed[k] for k in ('status','tests','selected_tests','source_identity')})
    for package in ('samsone356m_stage2_six_variants_eval','samsone356m_epoch2_permute_seed_eval','samsone356m_mesh_permute_acoustic_eval'):
        old=importlib.import_module(package+'.registry')
        assert not set(outputs.values())&{str(old.output(m,t)).replace(chr(92),'/') for m in old.MODELS for t in old.ROWS}
    from samsone356m_stage2_six_variants_eval import arguments as parent
    protocols={t:arguments.protocol(t)==parent.protocol(t) for t in registry.ROWS}
    assert all(protocols.values()) and sum(registry.ROWS.values())==9592
    commands={key:f'bash code/RSmol/run_{NAME}_3090.sh {key}' for key in registry.TARGETS}
    assert all(v in readme for v in commands.values())
    report=dict(status='IMPLEMENTATION_READY',validation_status=latest['status'],tests=latest['tests'],skipped=0,
        validation_seconds=latest['seconds'],validation_report_sha256=sha(evidence_path),source_identity=arguments.source_identity(),
        protected_sources=protected,sync_paths=len(sync),python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),
        exact_protocol_checks=protocols,models=models,sequential_adaptation=sequential,
        manifest_seal_sha256=registry.EXPECTED_SEAL,tasks=8,formal_result_total=19184,outputs=outputs,submission_commands=commands,
        model_group_commands={m:f'bash code/RSmol/run_{NAME}_3090.sh {m}' for m in registry.MODELS},
        adqa=dict(generated_total_per_model=3000,scope='full_original3000; trained_original_S2_v2_without_ADQA1000'),
        provenance='read-only source491-step3000 or old498-step214 bytes/SHA and header admission; only target4264 restored',
        bodylast='one complete BPE token at each last nonblank normalized original option body; empty body no query/injection; no label fallback',
        rm_update=dict(original_bytes=previous['bytes'],original_sha256=previous['sha256'],current_bytes=len(rm),original_suffix_preserved=True),
        production_executed=False,gpu_executed=False,remote_submitted=False,git_stage_commit_push_executed=False,
        local_limitations=evidence['scope'],new_artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    (ROOT/'audit_reports'/f'{NAME}_delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','source_identity','protected_sources','sync_paths','tasks','formal_result_total','rm_update')}))
    return 0


if __name__=='__main__':raise SystemExit(main())
