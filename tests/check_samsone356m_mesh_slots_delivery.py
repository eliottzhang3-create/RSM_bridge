"""Static delivery gate and source snapshot for the four isolated training routes."""
import argparse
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
CODE=ROOT/'code/RSmol'
INDEX=CODE/'samsone356m_mesh_slot_ablation'
REPORT=ROOT/'audit_reports/samsone356m_mesh_slots_delivery.json'
SNAPSHOT=ROOT/'audit_reports/samsone356m_mesh_slots_sources_before_cross.json'
PACKAGES=[f'samsone356m_mesh_l14_28x2_{s}slot'+('_stage2' if stage==2 else '') for s in (4,6) for stage in (1,2)]


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def source_paths():
    paths=[]
    for name in PACKAGES:
        paths += [p for p in (CODE/name).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.sh')]
        paths.append(CODE/('run_'+name+'_3090.sh'))
    paths += list((ROOT/'tests').glob('*samsone356m_mesh_b[46]_stage[12]*.py'))
    paths += [ROOT/'tests'/n for n in ('test_samsone356m_mesh_slot_isolation.py','validate_samsone356m_mesh_slots.py',
              'build_samsone356m_mesh_slot_variant.py','check_samsone356m_mesh_slots_delivery.py')]
    return sorted(set(paths))


def hashes(paths):
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def sync():
    paths=set((CODE/'samsone356m_mesh_l14_28x2_stage2/sync_files.txt').read_text(encoding='utf-8').splitlines())
    for name in PACKAGES:
        paths.update(p.relative_to(ROOT).as_posix() for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(f'code/RSmol/{name}/sync_files.txt')
        paths.add(f'code/RSmol/run_{name}_3090.sh')
    paths.update(p.relative_to(ROOT).as_posix() for p in INDEX.glob('*') if p.is_file())
    paths.add(INDEX.relative_to(ROOT).as_posix()+'/sync_files.txt')
    paths.update(p.relative_to(ROOT).as_posix() for p in source_paths())
    paths.update(f'audit_reports/samsone356m_mesh_b{s}_stage{stage}_validation.json' for s in (4,6) for stage in (1,2))
    paths.update(('audit_reports/samsone356m_mesh_slots_delivery.json','audit_reports/samsone356m_mesh_slots_sources_before_cross.json'))
    text='\n'.join(sorted(paths))+'\n'
    for folder in (INDEX,*[CODE/n for n in PACKAGES]):
        (folder/'sync_files.txt').write_text(text,encoding='utf-8',newline='\n')
    return sorted(paths)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',action='store_true');a=p.parse_args()
    if a.snapshot:
        dump(SNAPSHOT,dict(files=hashes(source_paths()),scope='before cross-route CPU tests; production code and test sources'))
        print('SOURCE_SNAPSHOT_WRITTEN');return
    sys.path.insert(0,str(CODE))
    files=hashes(source_paths())
    stable=files==json.loads(SNAPSHOT.read_text(encoding='utf-8'))['files']
    parent=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in parent.items() if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    rm=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'))
    preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()==rm['sha256']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    syntax=[];blocks=0
    for path in source_paths():
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
        elif path.suffix=='.sh':subprocess.run([bash,'-n',str(path)],check=True)
    for folder in (INDEX,*[CODE/n for n in PACKAGES]):
        for block in re.findall(r'```bash\n(.*?)```',(folder/'README.md').read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True);blocks+=1
    validations=[];total=0
    for slots in (4,6):
        for stage in (1,2):
            name=f'samsone356m_mesh_l14_28x2_{slots}slot'+('_stage2' if stage==2 else '')
            c=importlib.import_module(name+'.contract')
            path=ROOT/f'audit_reports/samsone356m_mesh_b{slots}_stage{stage}_validation.json'
            report=json.loads(path.read_text(encoding='utf-8'))
            module=f'test_samsone356m_mesh_b{slots}_stage{stage}'
            full=[r for r in report['validation_runs'] if r['selected_tests']==[module] and r['status']=='PASS_LOCAL_CPU' and r['code_identity']==c.code_identity()]
            if not full:raise ValueError('no successful current-code full test run: '+module)
            total+=full[-1]['tests']
            validations.append(dict(package=name,code_identity=c.code_identity(),full_tests=full[-1]['tests'],status='PASS_LOCAL_CPU',
                schema=c.SCHEMA,stage=c.STAGE,memory_slots=c.MEMORY_SLOTS,added_router_parameters=c.ADDED_ROUTER_PARAMETERS))
    cross_report=json.loads((ROOT/'audit_reports/samsone356m_mesh_b6_stage2_validation.json').read_text(encoding='utf-8'))
    cross=[r for r in cross_report['validation_runs'] if r['selected_tests']==['test_samsone356m_mesh_slot_isolation'] and r['status']=='PASS_LOCAL_CPU']
    if not cross:raise ValueError('missing successful cross-route tests')
    total+=cross[-1]['tests']
    # Create report before checking the sync list, which intentionally contains it.
    dump(REPORT,dict(status='CHECKING'))
    entries=sync();missing=[n for n in entries if not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    gates=dict(full_tests_current_code=True,cross_route_tests=True,source_stable_since_snapshot=stable,
               parent_sources_unchanged=not changed,rm_original_bytes_preserved=preserved,
               sync_complete=not missing,none_ignored=ignored.returncode==1)
    ok=all(gates.values())
    dump(REPORT,dict(status='PASS_LOCAL_CPU_DELIVERY' if ok else 'FAILED',gates=gates,
        implementations=validations,total_distinct_tests=total,cross_route_tests=cross[-1]['tests'],
        protected_files=len(parent),protected_changed=changed,source_sha256=files,sync_paths=len(entries),missing_sync=missing,
        git_ignore_returncode=ignored.returncode,ignored_paths=ignored.stdout,git_ignore_stderr=ignored.stderr,
        python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=blocks,
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN',
        caveats='Tiny native32/MeSH47 trained states and real CPU/Gloo; synthetic complete23086 metadata, tiny audio encoder/features and mocked conda/vc only. No actual production training or GPU feasibility claim.'))
    print(json.dumps(dict(status='PASS_LOCAL_CPU_DELIVERY' if ok else 'FAILED',gates=gates,tests=total,sync_paths=len(entries),protected_files=len(parent))))
    if not ok:raise SystemExit(1)


if __name__=='__main__':main()
