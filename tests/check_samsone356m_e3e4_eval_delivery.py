"""Stdlib delivery checks: exact targets, preserved parents and current CPU evidence."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/RSmol'))
from samsone356m_e3e4_eval import arguments,registry,submit
NAME=registry.PACKAGE.name


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected=arguments.verify_parents()
    evidence_path=ROOT/f'audit_reports/{NAME}_validation.json'
    evidence=json.loads(evidence_path.read_text(encoding='utf-8'));latest=evidence['latest']
    assert latest['selected_tests']==[f'test_{NAME}']
    assert latest['status']=='PASS_LOCAL_CPU' and latest['tests']==33 and latest['skipped']==0
    assert latest['source_identity']==arguments.source_identity()
    assert all(sha(ROOT/n)==value for n,value in latest['source_raw_sha256'].items())
    before=json.loads((registry.PACKAGE/'rm_before.json').read_text(encoding='utf-8'));rm=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(rm[-before['bytes']:]).hexdigest()==before['sha256']
    sync=(registry.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(sync)==len(set(sync)) and all((ROOT/n).is_file() for n in sync)
    assert not any('__pycache__' in n or '.hrm_test_runtime' in n or n.endswith(('.ckpt','.wav','.parquet','.zip')) for n in sync)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.returncode,ignored.stdout,ignored.stderr)
    files=[p for p in registry.PACKAGE.iterdir() if p.is_file()]
    files.extend([ROOT/'code/RSmol'/f'run_{NAME}_3090.sh',ROOT/'tests'/f'test_{NAME}.py',ROOT/'tests'/f'validate_{NAME}.py',
        ROOT/'tests'/f'build_{NAME}.py',Path(__file__),evidence_path])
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
    scopes=['RM.md',f'code/RSmol/{NAME}',f'code/RSmol/run_{NAME}_3090.sh',f'tests/test_{NAME}.py',f'tests/validate_{NAME}.py',
        f'tests/check_{NAME}_delivery.py',f'tests/build_{NAME}.py',f'audit_reports/{NAME}_validation.json',f'audit_reports/{NAME}_delivery.json']
    subprocess.run(['git','diff','--check','--',*scopes],check=True,cwd=ROOT)
    expected={
        'baseline_e3e4':(503,'formal_20261224_005544997685575',28830,7,'BaselineRestore'),
        'acoustic_e3e4':(501,'formal_20261223_234153122706875',373854,9,'AcousticRestore'),
        'repool_qo_e3e4':(502,'formal_20261224_005556463771862',1493983,11,'RepoolRestore'),
    }
    assert list(registry.MODELS)==list(expected)
    models={};outputs={};sequential=[]
    for key,(schema,run,added,groups,checks) in expected.items():
        spec=registry.MODELS[key]
        assert (spec['schema'],spec['run'],spec['added_parameters'])==(schema,run,added)
        assert (len(spec['schedule']),spec['core'],spec['slots'],len(spec['routers']))==(47,(13,28),5,6)
        assert registry.CONTRACTS[key]['recipe']['lora'] is False
        assert len(registry.CONTRACTS[key]['recipe']['peak_lr_by_role'])==groups
        assert spec['provenance_checkpoint'] in readme
        exact='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/'+spec['route']+'/'+run+'/formal/checkpoints/model--step-4264.ckpt'
        assert str(registry.checkpoint(key)).replace(chr(92),'/')==exact and exact in readme
        fields=registry.training_fields(key)
        assert fields['training_seed']==fields['evaluation_seed']==1234 and fields['training_text_epochs']==[3,4]
        assert fields['evaluation_option_order']=='original_benchmark_order'
        destinations={t:str(registry.output(key,t)).replace(chr(92),'/') for t in registry.ROWS}
        outputs.update({key+'-'+t:path for t,path in destinations.items()})
        models[key]=dict(schema=schema,checkpoint=exact,logical_layers=47,memory_slots=5,router_count=6,
            added_parameters=added,training_named_groups=groups,outputs=destinations,**fields)
        passed=next(v for v in evidence['validation_runs'] if v['selected_tests']==[f'test_{NAME}.{checks}']
            and v['status']=='PASS_LOCAL_CPU' and v['tests']==3 and v['skipped']==0)
        sequential.append({k:passed[k] for k in ('status','tests','selected_tests','source_identity')})
    jobs=submit.planned(submit.parse_args(['all','--check-args']))
    assert len(jobs)==12 and len({j.checkpoint for j in jobs})==3 and len(set(outputs.values()))==12
    for package in ('samsone356m_resume_bodylast_eval','samsone356m_mesh_permute_acoustic_eval'):
        import importlib
        old=importlib.import_module(package+'.registry')
        assert not set(outputs.values())&{str(old.output(m,t)).replace(chr(92),'/') for m in old.MODELS for t in old.ROWS}
    from samsone356m_stage2_six_variants_eval import arguments as parent
    protocols={t:arguments.protocol(t)==parent.protocol(t) for t in registry.ROWS}
    assert all(protocols.values()) and sum(registry.ROWS.values())==9592
    assert sha(registry.PACKAGE/'source_contract_495.json')=='bdf84bd29265021e2c80c861a16949657979ca1cd814f00949dc2a7f350ce217'
    commands={key:f'bash code/RSmol/run_{NAME}_3090.sh {key}' for key in registry.TARGETS}
    assert all(v in readme for v in commands.values())
    report=dict(status='IMPLEMENTATION_READY',validation_status=latest['status'],tests=latest['tests'],skipped=0,
        validation_seconds=latest['seconds'],validation_report_sha256=sha(evidence_path),source_identity=arguments.source_identity(),
        protected_sources=protected,sync_paths=len(sync),python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),
        exact_protocol_checks=protocols,models=models,sequential_adaptation=sequential,
        manifest_seal_sha256=registry.EXPECTED_SEAL,tasks=12,formal_result_total=28776,outputs=outputs,submission_commands=commands,
        model_group_commands={m:f'bash code/RSmol/run_{NAME}_3090.sh {m}' for m in registry.MODELS},
        provenance='all trained495 final4264 model-only initialization; new exact old E3/E4 views; original source five-group geometry/LRs admitted read-only; only target4264 restored',
        rm_update=dict(original_bytes=before['bytes'],original_sha256=before['sha256'],current_bytes=len(rm),original_suffix_preserved=True),
        production_executed=False,gpu_executed=False,remote_submitted=False,git_stage_commit_push_executed=False,
        local_limitations=evidence['scope'],new_artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    (ROOT/f'audit_reports/{NAME}_delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','source_identity','protected_sources','sync_paths','tasks','formal_result_total','rm_update')}))
    return 0


if __name__=='__main__':raise SystemExit(main())
