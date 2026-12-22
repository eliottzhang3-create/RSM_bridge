"""Stdlib final delivery checks; no remote reads, ML imports or real submissions."""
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
from samsone356m_stage2_six_variants_eval import arguments,registry,submit
NAME=registry.PACKAGE.name

# Independent user-request bindings, not derived from the production registry.
EXPECTED={
    'nonloop_choice_ce01':(473,'samsone356m_nonloop_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_010729996066253',None,32,0,0,False,.1),
    'mesh_choice_ce01':(474,'samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_010738292447688',(13,28),47,5,28830,False,.1),
    'mesh_final_read_output':(469,'samsone356m_mesh_final_read_output_stage2_5slot_fp32_2epochs_gbs128_rf6e5_v1','formal_20261222_000928247176230',(13,28),47,5,33630,True,0.),
    'mesh_l10_24':(481,'samsone356m_mesh_l10_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_010854588024350',(9,24),47,5,28830,False,0.),
    'mesh_l10_28':(482,'samsone356m_mesh_l10_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_010902163003239',(9,28),51,5,28830,False,0.),
    'mesh_l14_24':(483,'samsone356m_mesh_l14_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1','formal_20261222_010910036951267',(13,24),43,5,28830,False,0.),
}


def sha(path,lf=False):
    value=path.read_bytes()
    return hashlib.sha256(value.replace(b'\r\n',b'\n') if lf else value).hexdigest()


def main():
    protected=arguments.verify_parents()
    path=ROOT/'audit_reports'/f'{NAME}_validation.json'
    validation=json.loads(path.read_text(encoding='utf-8'));latest=validation['latest']
    assert latest['status']=='PASS_LOCAL_CPU' and latest['tests']==31 and latest['skipped']==0,latest
    assert latest['selected_tests']==[f'test_{NAME}']
    assert latest['source_identity']==arguments.source_identity()
    assert all(sha(ROOT/n)==v for n,v in latest['source_raw_sha256'].items())
    names=['NonloopChoiceRestore','MeshChoiceRestore','FinalReadRestore','L10L24Restore','L10L28Restore','L14L24Restore']
    sequential=[v for v in validation['validation_runs'] if len(v['selected_tests'])==1 and v['selected_tests'][0].split('.')[-1] in names]
    assert [v['selected_tests'][0].split('.')[-1] for v in sequential]==names
    assert all(v['tests']==3 and v['skipped']==0 and v['status']=='PASS_LOCAL_CPU' for v in sequential)
    rm_before=json.loads((registry.PACKAGE/'rm_before.json').read_text(encoding='utf-8'));rm=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(rm[-rm_before['bytes']:]).hexdigest()==rm_before['sha256']
    sync=(registry.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(set(sync))==len(sync) and all((ROOT/n).is_file() for n in sync)
    assert not any('__pycache__' in n or '.hrm_test_runtime' in n or n.endswith(('.ckpt','.wav','.parquet','.zip')) for n in sync)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(sync)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.returncode,ignored.stdout,ignored.stderr)
    created=[p for p in registry.PACKAGE.iterdir() if p.is_file()]
    created.extend([ROOT/'code/RSmol'/f'run_{NAME}_3090.sh',ROOT/'tests'/f'test_{NAME}.py',ROOT/'tests'/f'validate_{NAME}.py',Path(__file__),path])
    assert all(p.relative_to(ROOT).as_posix() in sync for p in created)
    for file in created:
        content=file.read_text(encoding='utf-8')
        if file.suffix=='.py':ast.parse(content,feature_version=(3,10))
        assert all(line==line.rstrip() for line in content.splitlines()),file
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for file in (registry.PACKAGE/'run.sh',ROOT/'code/RSmol'/f'run_{NAME}_3090.sh'):subprocess.run([bash,'-n',str(file)],check=True)
    readme=(registry.PACKAGE/'README.md').read_text(encoding='utf-8')
    blocks=re.findall(r'```bash\n(.*?)```',readme,re.S)
    for block in blocks:subprocess.run([bash,'-n'],input=block,text=True,check=True)
    scopes=['RM.md',f'code/RSmol/{NAME}',f'code/RSmol/run_{NAME}_3090.sh',f'tests/test_{NAME}.py',f'tests/validate_{NAME}.py',f'tests/check_{NAME}_delivery.py',f'audit_reports/{NAME}_validation.json',f'audit_reports/{NAME}_delivery.json']
    subprocess.run(['git','diff','--check','--',*scopes],check=True,cwd=ROOT)
    assert list(registry.MODELS)==list(EXPECTED)
    outputs=[];models={}
    for key,(schema,route,run,core,layers,slots,added,U,choice) in EXPECTED.items():
        spec=registry.MODELS[key]
        assert (spec['schema'],spec['route'],spec['run'],spec['core'],len(spec['schedule']),spec['slots'],spec['added_parameters'],spec['output_projection'],spec['choice_weight'])==(schema,route,run,core,layers,slots,added,U,choice)
        exact='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/'+route+'/'+run+'/formal/checkpoints/model--step-4264.ckpt'
        assert str(registry.checkpoint(key)).replace('\\','/')==exact
        assert exact in readme
        jobs=submit.planned(submit.parse_args([key,'--check-args']))
        assert len(jobs)==4 and len({j.checkpoint for j in jobs})==1
        destinations={j.benchmark:str(registry.output(key,j.benchmark)).replace('\\','/') for j in jobs}
        outputs.extend(destinations.values())
        models[key]=dict(schema=schema,stage=spec['stage'],initialization_kind=spec['initialization_kind'],choice_weight=choice,
            core_indices_0based=list(range(*core)) if core else None,logical_layers=layers,memory_slots=slots,router_count=len(spec['routers']),
            added_parameters=added,output_projection=U,checkpoint=exact,outputs=destinations,formal_result_count=sum(registry.ROWS.values()))
    assert len(outputs)==len(set(outputs))==24
    jobs=submit.planned(submit.parse_args(['all','--check-args']))
    assert len(jobs)==24 and len({j.checkpoint for j in jobs})==6
    for package in ('samsone356m_direct_s2_ablation_eval','samsone356m_direct_s2_loop_variants_eval'):
        import importlib
        old=importlib.import_module(package+'.registry')
        assert not set(outputs)&{str(old.output(m,t)).replace('\\','/') for m in old.MODELS for t in old.ROWS}
    from samsone356m_direct_s2_ablation_eval import arguments as parent
    protocols={t:arguments.protocol(t)==parent.protocol(t) for t in registry.ROWS};assert all(protocols.values())
    commands={key:f'bash code/RSmol/run_{NAME}_3090.sh {key}' for key in registry.TARGETS}
    assert all(command in readme for command in commands.values())
    report=dict(status='IMPLEMENTATION_READY',validation_status=latest['status'],tests=31,skipped=0,
        validation_seconds=latest['seconds'],validation_report_sha256=sha(path),source_identity=arguments.source_identity(),
        protected_sources=protected,sync_paths=len(sync),python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),
        exact_protocol_checks=protocols,manifest_seal_sha256=registry.EXPECTED_SEAL,tasks=24,formal_result_total=6*sum(registry.ROWS.values()),
        models=models,submission_commands=commands,model_group_commands={m:f'bash code/RSmol/run_{NAME}_3090.sh {m}' for m in registry.MODELS},
        sequential_adaptation_evidence=[{k:v[k] for k in ('tests','status','selected_tests','source_identity')} for v in sequential],
        rm_update=dict(original_bytes=rm_before['bytes'],original_sha256=rm_before['sha256'],current_bytes=len(rm),original_suffix_preserved=True),
        production_executed=False,gpu_executed=False,remote_submitted=False,git_stage_commit_push_executed=False,
        local_limitations=validation['scope'],new_artifact_sha256_lf={p.relative_to(ROOT).as_posix():sha(p,True) for p in sorted(created)})
    (ROOT/'audit_reports'/f'{NAME}_delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','source_identity','protected_sources','sync_paths','tasks','formal_result_total','rm_update')}))
    return 0


if __name__=='__main__':raise SystemExit(main())
