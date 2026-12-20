"""Static source/protection/sync gate for the isolated three-loop six-slot pair."""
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
INDEX=CODE/'samsone356m_mesh_l3_b6'
REPORT=ROOT/'audit_reports/samsone356m_mesh_l3_b6_delivery.json'
SNAPSHOT=ROOT/'audit_reports/samsone356m_mesh_l3_b6_sources_before_cross.json'
PACKAGES=['samsone356m_mesh_l14_28x3_6slot','samsone356m_mesh_l14_28x3_6slot_stage2']


def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def source_paths():
    paths=[]
    for name in PACKAGES:
        paths += [p for p in (CODE/name).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.sh')]
        paths.append(CODE/('run_'+name+'_3090.sh'))
    paths += list((ROOT/'tests').glob('*samsone356m_mesh_l3_b6*.py'))
    return sorted(set(paths))


def hashes(paths):return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def sync():
    paths=set((CODE/'samsone356m_mesh_slot_ablation/sync_files.txt').read_text(encoding='utf-8').splitlines())
    for folder in (INDEX,*[CODE/n for n in PACKAGES]):
        paths.update(p.relative_to(ROOT).as_posix() for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(folder.relative_to(ROOT).as_posix()+'/sync_files.txt')
    paths.update(p.relative_to(ROOT).as_posix() for p in source_paths())
    paths.update(f'audit_reports/samsone356m_mesh_l3_b6_stage{stage}_validation.json' for stage in (1,2))
    paths.update(('audit_reports/samsone356m_mesh_l3_b6_delivery.json','audit_reports/samsone356m_mesh_l3_b6_sources_before_cross.json'))
    text='\n'.join(sorted(paths))+'\n'
    for folder in (INDEX,*[CODE/n for n in PACKAGES]):(folder/'sync_files.txt').write_text(text,encoding='utf-8',newline='\n')
    return sorted(paths)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',action='store_true');a=p.parse_args()
    if a.snapshot:
        dump(SNAPSHOT,dict(files=hashes(source_paths()),scope='new L3/B6 pair and tests before cross-route validation'))
        print('SOURCE_SNAPSHOT_WRITTEN');return
    sys.path.insert(0,str(CODE));files=hashes(source_paths())
    stable=files==json.loads(SNAPSHOT.read_text(encoding='utf-8'))['files']
    parent=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in parent.items() if not (ROOT/n).is_file() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    rm=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'))
    preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-rm['bytes']:]).hexdigest()==rm['sha256']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';blocks=0
    for path in source_paths():
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
        elif path.suffix=='.sh':subprocess.run([bash,'-n',str(path)],check=True)
    for folder in (INDEX,*[CODE/n for n in PACKAGES]):
        for block in re.findall(r'```bash\n(.*?)```',(folder/'README.md').read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True);blocks+=1
    validations=[];total=0
    for stage,name in enumerate(PACKAGES,1):
        c=importlib.import_module(name+'.contract')
        report=json.loads((ROOT/f'audit_reports/samsone356m_mesh_l3_b6_stage{stage}_validation.json').read_text(encoding='utf-8'))
        module=f'test_samsone356m_mesh_l3_b6_stage{stage}'
        full=[r for r in report['validation_runs'] if r['selected_tests']==[module] and r['status']=='PASS_LOCAL_CPU' and r['code_identity']==c.code_identity()]
        if not full:raise ValueError('missing successful current-code full run: '+module)
        total+=full[-1]['tests']
        validations.append(dict(package=name,code_identity=c.code_identity(),full_tests=full[-1]['tests'],schema=c.SCHEMA,
            stage=c.STAGE,logical_layers=62,memory_slots=6,routers=8,added_router_parameters=46128))
    report=json.loads((ROOT/'audit_reports/samsone356m_mesh_l3_b6_stage1_validation.json').read_text(encoding='utf-8'))
    cross=[r for r in report['validation_runs'] if r['selected_tests']==['test_samsone356m_mesh_l3_b6_isolation'] and r['status']=='PASS_LOCAL_CPU']
    if not cross:raise ValueError('missing successful isolation tests')
    total+=cross[-1]['tests'];dump(REPORT,dict(status='CHECKING'))
    entries=sync();missing=[n for n in entries if not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    gates=dict(full_tests_current_code=True,cross_tests=True,source_stable=stable,protected_unchanged=not changed,
               rm_preserved=preserved,sync_complete=not missing,none_ignored=ignored.returncode==1)
    ok=all(gates.values())
    dump(REPORT,dict(status='PASS_LOCAL_CPU_DELIVERY' if ok else 'FAILED',gates=gates,implementations=validations,
        distinct_tests=total,cross_tests=cross[-1]['tests'],source_sha256=files,protected_files=len(parent),protected_changed=changed,
        sync_paths=len(entries),missing_sync=missing,git_ignore_returncode=ignored.returncode,ignored_paths=ignored.stdout,
        git_ignore_stderr=ignored.stderr,python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=blocks,
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN',
        caveats='Tiny real native32/MeSH62 CPU/Gloo and sealed data/WAV. Tiny encoder/features, complete23086 metadata and conda/vc are explicit fixtures; no real GPU feasibility or convergence claim.'))
    print(json.dumps(dict(status='PASS_LOCAL_CPU_DELIVERY' if ok else 'FAILED',gates=gates,tests=total,sync_paths=len(entries),protected_files=len(parent))))
    if not ok:raise SystemExit(1)


if __name__=='__main__':main()
