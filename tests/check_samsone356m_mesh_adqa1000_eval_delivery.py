"""Stdlib checks for exact schema484 request and current local CPU evidence."""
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
from samsone356m_mesh_adqa1000_eval import arguments,registry,submit
NAME=registry.PACKAGE.name


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected=arguments.verify_parents()
    evidence_path=ROOT/'audit_reports'/f'{NAME}_validation.json'
    evidence=json.loads(evidence_path.read_text(encoding='utf-8'));latest=evidence['latest']
    assert latest['selected_tests']==[f'test_{NAME}']
    assert latest['status']=='PASS_LOCAL_CPU' and latest['tests']==15 and latest['skipped']==0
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
    assert list(registry.MODELS)==['mesh_adqa1000']
    s=registry.MODELS[registry.KEY]
    assert (s['schema'],s['stage'],s['run'],s['core'],s['slots'],s['loops'],len(s['schedule']),len(s['routers']),s['added_parameters'])==(484,'MESH_DIRECT_S2_ADQA1000','formal_20261222_135538436083379',(13,28),5,2,47,6,28830)
    assert not s['output_projection'] and s['choice_weight']==0. and s['initialization_kind']==registry.DIRECT
    route='samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_5slot_fp32_2epochs_gbs128_s1lr_v1'
    exact='/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/'+route+'/formal_20261222_135538436083379/formal/checkpoints/model--step-4264.ckpt'
    assert str(registry.checkpoint()).replace(chr(92),'/')==exact and exact in readme
    jobs=submit.planned(submit.parse_args(['all','--check-args']))
    outputs={j.benchmark:str(registry.output(j.model,j.benchmark)).replace(chr(92),'/') for j in jobs}
    assert len(jobs)==4 and len({j.checkpoint for j in jobs})==1 and len(set(outputs.values()))==4
    for package in ('samsone356m_stage2_six_variants_eval','samsone356m_direct_s2_ablation_eval','samsone356m_epoch2_permute_seed_eval'):
        old=importlib.import_module(package+'.registry')
        assert not set(outputs.values())&{str(old.output(m,t)).replace(chr(92),'/') for m in old.MODELS for t in old.ROWS}
    from samsone356m_stage2_six_variants_eval import arguments as parent
    protocols={t:arguments.protocol(t)==parent.protocol(t) for t in registry.ROWS}
    assert all(protocols.values()) and sum(registry.ROWS.values())==9592
    commands={t:f'bash code/RSmol/run_{NAME}_3090.sh {t}' for t in registry.ROWS}
    assert all(v in readme for v in commands.values())
    report=dict(status='IMPLEMENTATION_READY',validation_status=latest['status'],tests=latest['tests'],skipped=0,
        validation_seconds=latest['seconds'],validation_report_sha256=sha(evidence_path),source_identity=arguments.source_identity(),
        protected_sources=protected,sync_paths=len(sync),python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=len(blocks),
        exact_protocol_checks=protocols,checkpoint=exact,schema=484,logical_layers=47,memory_slots=5,router_count=6,
        manifest_seal_sha256=registry.EXPECTED_SEAL,tasks=4,formal_result_total=9592,outputs=outputs,submission_commands=commands,
        adqa=dict(generated_total=3000,primary='nonselected_2000',training_diagnostic='selected_train_1000',reference_only='full_3000_reference',
            partition_source='existing sealed S2-v3 manifest and two original split JSONLs; checkpoint dataset seal bound',
            audio_overlap='encoded content SHA intersection audited; question nonselection is not audio disjointness'),
        rm_update=dict(original_bytes=previous['bytes'],original_sha256=previous['sha256'],current_bytes=len(rm),original_suffix_preserved=True),
        production_executed=False,gpu_executed=False,remote_submitted=False,git_stage_commit_push_executed=False,
        local_limitations=evidence['scope'],new_artifact_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)})
    (ROOT/'audit_reports'/f'{NAME}_delivery.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','tests','skipped','source_identity','protected_sources','sync_paths','tasks','formal_result_total','rm_update')}))
    return 0


if __name__=='__main__':raise SystemExit(main())
