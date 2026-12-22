"""Stdlib delivery checks: exact requests, current evidence and old-source preservation."""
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
from samsone356m_epoch2_permute_seed_eval import arguments,registry,submit
NAME=registry.PACKAGE.name
EXPECTED={
    't1':(491,'samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_145903033622755',None,32,0,0,1234,True),
    't2':(492,'samsone356m_t2_mesh_l14_24_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_150453611966425',(13,24),43,5,28830,1234,True),
    't3':(493,'samsone356m_t3_mesh_l14_24_seed2026_5slot_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_151039633242928',(13,24),43,5,28830,2026,False),
    't4':(494,'samsone356m_t4_nonloop_seed2026_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_151443575130937',None,32,0,0,2026,False),
}


def sha(path,lf=False):
    data=path.read_bytes()
    return hashlib.sha256(data.replace(b'\r\n',b'\n') if lf else data).hexdigest()


def main():
    protected=arguments.verify_parents()
    evidence_path=ROOT/'audit_reports'/f'{NAME}_validation.json'
    evidence=json.loads(evidence_path.read_text(encoding='utf-8'));latest=evidence['latest']
    full=next(v for v in reversed(evidence['validation_runs']) if v['selected_tests']==[f'test_{NAME}'])
    assert full['status']=='PASS_LOCAL_CPU' and full['tests']==23 and full['skipped']==0,full
    assert latest['status']=='PASS_LOCAL_CPU' and latest['skipped']==0 and latest['source_identity']==arguments.source_identity()
    assert all(sha(ROOT/n)==value for n,value in latest['source_raw_sha256'].items())
    formatting=None
    if latest['selected_tests']!=[f'test_{NAME}']:
        assert latest['tests']==1 and latest['selected_tests']==[f'test_{NAME}.Architecture.test_protocols_reader_and_scorer_semantics_equal_existing_four_tasks']
        previous,current=full['source_raw_sha256'],latest['source_raw_sha256']
        assert previous.keys()==current.keys()
        changed=[n for n in previous if previous[n]!=current[n]]
        expected=f'code/RSmol/{NAME}/pro_scoring.py'
        assert changed==[expected],changed
        data=(ROOT/expected).read_bytes()
        # Reconstruct the EXACT fully tested bytes. No behavior or other byte
        # changed: one final LF was removed to satisfy new-file diff checks.
        assert hashlib.sha256(data+b'\n').hexdigest()==previous[expected]
        assert ast.dump(ast.parse(data))==ast.dump(ast.parse(data+b'\n'))
        old_identity={p.relative_to(ROOT).as_posix():sha(p,True) for p in arguments.source_files()}
        old_identity[expected]=previous[expected]
        assert registry.common.sha(old_identity)==full['source_identity']
        formatting=dict(path=expected,change='removed exactly one terminal blank line',
            full_test_source_identity=full['source_identity'],current_source_identity=latest['source_identity'],
            old_bytes_reconstructed_and_sha_verified=True,entire_module_ast_equal=True,
            original_reader_scorer_protocol_recheck_tests=latest['tests'])
    names=['T1Restore','T2Restore','T3Restore','T4Restore']
    sequential=[v for v in evidence['validation_runs'] if len(v['selected_tests'])==1 and v['selected_tests'][0].split('.')[-1] in names]
    assert [v['selected_tests'][0].split('.')[-1] for v in sequential]==names
    assert all(v['tests']==3 and v['skipped']==0 and v['status']=='PASS_LOCAL_CPU' for v in sequential)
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
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for p in (registry.PACKAGE/'run.sh',ROOT/'code/RSmol'/f'run_{NAME}_3090.sh'):subprocess.run([bash,'-n',str(p)],check=True)
    readme=(registry.PACKAGE/'README.md').read_text(encoding='utf-8')
    blocks=re.findall(r'```bash\n(.*?)```',readme,re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    scopes=['RM.md',f'code/RSmol/{NAME}',f'code/RSmol/run_{NAME}_3090.sh',f'tests/test_{NAME}.py',f'tests/validate_{NAME}.py',f'tests/check_{NAME}_delivery.py',f'audit_reports/{NAME}_validation.json',f'audit_reports/{NAME}_delivery.json']
    subprocess.run(['git','diff','--check','--',*scopes],check=True,cwd=ROOT)
    assert list(registry.MODELS)==list(EXPECTED)
    outputs=[];models={}
    for key,(schema,route,run,core,layers,slots,added,seed,permuted) in EXPECTED.items():
        s=registry.MODELS[key]
        assert (s['schema'],s['route'],s['run'],s['core'],len(s['schedule']),s['slots'],s['added_parameters'],s['training_seed'])==(schema,route,run,core,layers,slots,added,seed)
        assert s['stage']==key.upper()+'_DIRECT_S2' and s['experiment_id']==key.upper()
        assert not s['output_projection'] and s['choice_weight']==0. and s['initialization_kind']==registry.DIRECT
        policy=s['training_text_view_policy']
        assert policy['epoch1']=='original' and policy['epoch2']==('uniform_all24_including_identity' if permuted else 'original')
        if permuted:assert policy['version']=='s2_epoch2_uniform24_v1' and policy['permutation_seed']==1234
        exact='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/'+route+'/'+run+'/formal/checkpoints/model--step-4264.ckpt'
        assert str(registry.checkpoint(key)).replace('\\','/')==exact and exact in readme
        jobs=submit.planned(submit.parse_args([key,'--check-args']))
        assert len(jobs)==4 and len({j.checkpoint for j in jobs})==1
        destinations={j.benchmark:str(registry.output(key,j.benchmark)).replace('\\','/') for j in jobs}
        outputs.extend(destinations.values())
        models[key]=dict(schema=schema,stage=s['stage'],**registry.training_fields(key),
            core_indices_0based=list(range(*core)) if core else None,logical_layers=layers,memory_slots=slots,
            router_count=len(s['routers']),added_parameters=added,checkpoint=exact,outputs=destinations,formal_result_count=sum(registry.ROWS.values()))
    assert len(outputs)==len(set(outputs))==16
    jobs=submit.planned(submit.parse_args(['all','--check-args']))
    assert len(jobs)==16 and len({j.checkpoint for j in jobs})==4
    for package in ('samsone356m_stage2_six_variants_eval','samsone356m_direct_s2_ablation_eval','samsone356m_direct_s2_loop_variants_eval'):
        old=importlib.import_module(package+'.registry')
        assert not set(outputs)&{str(old.output(m,t)).replace('\\','/') for m in old.MODELS for t in old.ROWS}
    from samsone356m_stage2_six_variants_eval import arguments as parent
    protocols={t:arguments.protocol(t)==parent.protocol(t) for t in registry.ROWS}
    assert all(protocols.values()) and all(arguments.protocol(t)['seed']==1234 for t in registry.ROWS)
    commands={key:f'bash code/RSmol/run_{NAME}_3090.sh {key}' for key in registry.TARGETS}
    assert all(v in readme for v in commands.values())
    report=dict(status='IMPLEMENTATION_READY',validation_status=latest['status'],tests=23,skipped=0,
        validation_seconds=full['seconds'],validation_report_sha256=sha(evidence_path),source_identity=arguments.source_identity(),
        full_test_source_identity=full['source_identity'],format_only_finalization=formatting,
        protected_sources=protected,sync_paths=len(sync),python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),
        exact_protocol_checks=protocols,manifest_seal_sha256=registry.EXPECTED_SEAL,tasks=16,formal_result_total=4*sum(registry.ROWS.values()),
        models=models,submission_commands=commands,model_group_commands={m:f'bash code/RSmol/run_{NAME}_3090.sh {m}' for m in registry.MODELS},
        sequential_adaptation_evidence=[{k:v[k] for k in ('tests','status','selected_tests','source_identity')} for v in sequential],
        rm_update=dict(original_bytes=previous['bytes'],original_sha256=previous['sha256'],current_bytes=len(rm),original_suffix_preserved=True),
        production_executed=False,gpu_executed=False,remote_submitted=False,git_stage_commit_push_executed=False,
        local_limitations=evidence['scope'],new_artifact_sha256_lf={p.relative_to(ROOT).as_posix():sha(p,True) for p in sorted(files)})
    (ROOT/'audit_reports'/f'{NAME}_delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','source_identity','protected_sources','sync_paths','tasks','formal_result_total','rm_update')}))
    return 0


if __name__=='__main__':raise SystemExit(main())
