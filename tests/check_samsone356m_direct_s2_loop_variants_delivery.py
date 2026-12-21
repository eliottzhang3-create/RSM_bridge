"""Stdlib-only final delivery checks; never load remote assets or submit jobs."""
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
from samsone356m_direct_s2_loop_variants_eval import arguments,registry,submit

NAME=registry.PACKAGE.name


def sha(path,lf=False):
    value=path.read_bytes()
    return hashlib.sha256(value.replace(b'\r\n',b'\n') if lf else value).hexdigest()


def main():
    protected=arguments.verify_parents()
    path=ROOT/'audit_reports'/f'{NAME}_validation.json'
    validation=json.loads(path.read_text(encoding='utf-8'))
    latest=validation['latest']
    assert latest['status']=='PASS_LOCAL_CPU' and latest['tests']==16 and latest['skipped']==0,latest
    assert latest['selected_tests']==[f'test_{NAME}']
    assert latest['source_identity']==arguments.source_identity()
    assert all(sha(ROOT/n)==v for n,v in latest['source_raw_sha256'].items())
    sequential=[r for r in validation['validation_runs'] if r['selected_tests'] in
        ([f'test_{NAME}.MeshL3B6Restore'],[f'test_{NAME}.LoopL2Restore'])]
    assert [r['selected_tests'][0].split('.')[-1] for r in sequential]==['MeshL3B6Restore','LoopL2Restore']
    assert all(r['tests']==3 and r['skipped']==0 and r['status']=='PASS_LOCAL_CPU' for r in sequential)
    rm_before=json.loads((registry.PACKAGE/'rm_before.json').read_text(encoding='utf-8'))
    rm=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(rm[-rm_before['bytes']:]).hexdigest()==rm_before['sha256']
    sync=(registry.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(set(sync))==len(sync) and not any(not (ROOT/n).is_file() for n in sync)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.returncode,ignored.stdout,ignored.stderr)
    created=[*registry.PACKAGE.iterdir(),ROOT/'code/RSmol'/f'run_{NAME}_3090.sh',
        ROOT/'tests'/f'test_{NAME}.py',ROOT/'tests'/f'validate_{NAME}.py',Path(__file__),path]
    created=[p for p in created if p.is_file()]
    assert all(p.relative_to(ROOT).as_posix() in sync for p in created)
    assert not any('__pycache__' in n or '.hrm_test_runtime' in n or n.endswith(('.ckpt','.wav','.parquet','.zip')) for n in sync)
    for file in created:
        if file.suffix=='.py':ast.parse(file.read_text(encoding='utf-8'),feature_version=(3,10))
        for index,line in enumerate(file.read_text(encoding='utf-8').splitlines(),1):
            assert line==line.rstrip(),(file,index,'trailing whitespace')
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in (registry.PACKAGE/'run.sh',ROOT/'code/RSmol'/f'run_{NAME}_3090.sh'):
        subprocess.run([bash,'-n',str(file)],check=True)
    blocks=re.findall(r'```bash\n(.*?)```',(registry.PACKAGE/'README.md').read_text(encoding='utf-8'),re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    scopes=['RM.md',f'code/RSmol/{NAME}',f'code/RSmol/run_{NAME}_3090.sh',f'tests/test_{NAME}.py',
        f'tests/validate_{NAME}.py',f'tests/check_{NAME.replace("_eval", "")}_delivery.py',
        f'audit_reports/{NAME}_validation.json',f'audit_reports/{NAME}_delivery.json']
    subprocess.run(['git','diff','--check','--',*scopes],check=True,cwd=ROOT)
    expected={
        'mesh_l3_b6':(466,'formal_20261221_012143721659172',3,6,8,62,46128),
        'loop_l2':(468,'formal_20261221_012713803341438',2,0,0,47,0),
    }
    assert set(registry.MODELS)==set(expected)
    models={}
    outputs=[]
    for key,(schema,run,loops,slots,routers,layers,added) in expected.items():
        spec=registry.MODELS[key]
        assert (spec['schema'],spec['run'],spec['loops'],spec['slots'],len(spec['routers']),len(spec['schedule']),spec['added_parameters'])==(schema,run,loops,slots,routers,layers,added)
        jobs=submit.planned(submit.parse_args([key,'--check-args']))
        assert len(jobs)==4 and len({j.checkpoint for j in jobs})==1
        destination={j.benchmark:str(registry.output(key,j.benchmark)).replace('\\','/') for j in jobs}
        outputs.extend(destination.values())
        models[key]=dict(schema=schema,stage=spec['stage'],loops=loops,memory_slots=slots,router_count=routers,
            logical_layers=layers,added_parameters=added,source_run=run,checkpoint=str(registry.checkpoint(key)).replace('\\','/'),
            outputs=destination,formal_result_count=sum(registry.ROWS.values()),submit=f'bash code/RSmol/run_{NAME}_3090.sh {key}')
    assert len(outputs)==len(set(outputs))==8
    jobs=submit.planned(submit.parse_args(['all','--check-args']))
    assert len(jobs)==8 and len({j.checkpoint for j in jobs})==2
    from samsone356m_direct_s2_ablation_eval import registry as parent
    assert not set(outputs)&{str(parent.output(m,t)).replace('\\','/') for m in parent.MODELS for t in parent.ROWS}
    from samsone356m_direct_s2_ablation_eval import arguments as parent_arguments
    protocols={t:arguments.protocol(t)==parent_arguments.protocol(t) for t in registry.ROWS}
    assert all(protocols.values())
    report=dict(status='IMPLEMENTATION_READY',validation_status=latest['status'],tests=latest['tests'],skipped=0,
        validation_seconds=latest['seconds'],validation_report_sha256=sha(path),source_identity=arguments.source_identity(),
        protected_sources=protected,sync_paths=len(sync),python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),
        exact_protocol_checks=protocols,manifest_seal_sha256=registry.EXPECTED_SEAL,tasks=8,formal_result_total=2*sum(registry.ROWS.values()),
        models=models,submission_commands={key:f'bash code/RSmol/run_{NAME}_3090.sh {key}' for key in registry.TARGETS},
        sequential_adaptation_evidence=[{k:r[k] for k in ('tests','status','selected_tests','source_identity')} for r in sequential],
        rm_update=dict(original_bytes=rm_before['bytes'],original_sha256=rm_before['sha256'],current_bytes=len(rm),original_suffix_preserved=True),
        production_executed=False,gpu_executed=False,remote_submitted=False,git_stage_commit_push_executed=False,
        local_limitations=validation['scope'],new_artifact_sha256_lf={p.relative_to(ROOT).as_posix():sha(p,True) for p in sorted(created)})
    output=ROOT/'audit_reports'/f'{NAME}_delivery.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','source_identity','protected_sources','sync_paths','tasks','formal_result_total','rm_update')},ensure_ascii=False))
    return 0


if __name__=='__main__':raise SystemExit(main())
