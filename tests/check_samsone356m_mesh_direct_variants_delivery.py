"""Delivery gate for three in-place public launchers and private direct-S2 runtimes."""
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
from build_samsone356m_mesh_direct_variants import VARIANTS,mutable_paths

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol';INDEX=CODE/'samsone356m_mesh_direct_s2_variants'
REPORT=ROOT/'audit_reports/samsone356m_mesh_direct_variants_delivery.json'
SNAPSHOT=ROOT/'audit_reports/samsone356m_mesh_direct_variants_sources_before_cross.json'


def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def source_paths():
    paths=[]
    for v in VARIANTS.values():
        paths += [p for p in (CODE/v['package']).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.sh')]
        paths.append(CODE/v['entry'])
    paths += list((ROOT/'tests').glob('*samsone356m_mesh_direct_s2_l[23]_b[46]*.py'))
    paths += list((ROOT/'tests').glob('*samsone356m_mesh_direct_variants*.py'))
    return sorted(set(paths))


def hashes(paths):return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def sync():
    paths=set((CODE/'samsone356m_mesh_l3_b6/sync_files.txt').read_text(encoding='utf-8').splitlines())
    paths.update((CODE/'samsone356m_mesh_l14_28x2_stage2_from_released/sync_files.txt').read_text(encoding='utf-8').splitlines())
    for folder in (INDEX,*[CODE/v['package'] for v in VARIANTS.values()]):
        paths.update(p.relative_to(ROOT).as_posix() for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(folder.relative_to(ROOT).as_posix()+'/sync_files.txt')
    paths.update(p.relative_to(ROOT).as_posix() for p in source_paths())
    paths.update(p.relative_to(ROOT).as_posix() for p in mutable_paths())
    paths.update(f'audit_reports/samsone356m_mesh_direct_{key}_validation.json' for key in VARIANTS)
    paths.update((REPORT.relative_to(ROOT).as_posix(),SNAPSHOT.relative_to(ROOT).as_posix()))
    text='\n'.join(sorted(paths))+'\n'
    for folder in (INDEX,*[CODE/v['package'] for v in VARIANTS.values()]):
        (folder/'sync_files.txt').write_text(text,encoding='utf-8',newline='\n')
    return sorted(paths)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',action='store_true');args=p.parse_args()
    if args.snapshot:
        dump(SNAPSHOT,dict(files=hashes(source_paths()),scope='all three final direct-S2 runtime/entry/test sources before cross checks'))
        print('SOURCE_SNAPSHOT_WRITTEN');return
    sys.path.insert(0,str(CODE));files=hashes(source_paths())
    stable=files==json.loads(SNAPSHOT.read_text(encoding='utf-8'))['files']
    parent=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in parent.items() if not (ROOT/n).is_file() or hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=h]
    baseline=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'))
    preserved=hashlib.sha256((ROOT/'RM.md').read_bytes()[-baseline['bytes']:]).hexdigest()==baseline['sha256']
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';blocks=0
    for path in source_paths():
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
        elif path.suffix=='.sh':subprocess.run([bash,'-n',str(path)],check=True)
    for folder in (INDEX,*[CODE/v['package'] for v in VARIANTS.values()]):
        for block in re.findall(r'```bash\n(.*?)```',(folder/'README.md').read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True);blocks+=1
    implementations=[];total=0
    for key,v in VARIANTS.items():
        c=importlib.import_module(v['package']+'.contract')
        report=json.loads((ROOT/f'audit_reports/samsone356m_mesh_direct_{key}_validation.json').read_text(encoding='utf-8'))
        full=[r for r in report['validation_runs'] if r['selected_tests']==['test_samsone356m_mesh_direct_s2_'+key]
              and r['status']=='PASS_LOCAL_CPU' and r['code_identity']==c.code_identity()]
        if not full:raise ValueError('missing current-code full tests: '+key)
        total+=full[-1]['tests']
        implementations.append(dict(variant=key,entry=c.ENTRYPOINT,package=v['package'],schema=c.SCHEMA,stage=c.STAGE,
            code_identity=c.code_identity(),full_tests=full[-1]['tests'],geometry=c.geometry(272824),
            logical_layers=len(c.TRACE),memory_slots=c.MEMORY_SLOTS,routers=c.ROUTER_COUNT,router_init=c.ROUTER_INIT_NAME))
    report=json.loads((ROOT/'audit_reports/samsone356m_mesh_direct_l2_b4_validation.json').read_text(encoding='utf-8'))
    cross=[r for r in report['validation_runs'] if r['selected_tests']==['test_samsone356m_mesh_direct_variants'] and r['status']=='PASS_LOCAL_CPU']
    if not cross:raise ValueError('missing successful cross checks')
    total+=cross[-1]['tests'];dump(REPORT,dict(status='CHECKING'))
    entries=sync();missing=[n for n in entries if not (ROOT/n).is_file()]
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    authorized=json.loads((INDEX/'authorized_changes_before.json').read_text(encoding='utf-8'))['files']
    actual_authorized={n:dict(before_sha256=h,after_sha256=hashlib.sha256((ROOT/n).read_bytes()).hexdigest()) for n,h in authorized.items()}
    gates=dict(full_tests_current_code=True,cross_tests=True,source_stable=stable,protected_unchanged=not changed,
               rm_preserved=preserved,sync_complete=not missing,none_ignored=ignored.returncode==1)
    ok=all(gates.values())
    dump(REPORT,dict(status='PASS_LOCAL_CPU_DELIVERY' if ok else 'FAILED',gates=gates,implementations=implementations,
        distinct_tests=total,cross_tests=cross[-1]['tests'],source_sha256=files,protected_files=len(parent),protected_changed=changed,
        authorized_entry_document_changes=actual_authorized,sync_paths=len(entries),missing_sync=missing,
        git_ignore_returncode=ignored.returncode,ignored_sync=ignored.stdout,git_ignore_stderr=ignored.stderr,
        python310_ast='PASS',bash_syntax='PASS',readme_bash_blocks=blocks,
        production_checkpoint='REMOTE_ONLY_NOT_RUN',production_audio='REMOTE_ONLY_NOT_RUN',cuda_nccl='NOT_RUN',vc_submission='NOT_RUN',
        caveats='Tiny BF16/FP32 published tensor fixtures and CPU/Gloo, real sealed S2/WAV. Production published file, complete real audio, CUDA/NCCL and vc not run. Historical launcher hashes intentionally changed by user authorization.'))
    print(json.dumps(dict(status='PASS_LOCAL_CPU_DELIVERY' if ok else 'FAILED',gates=gates,tests=total,sync_paths=len(entries),protected_files=len(parent))))
    if not ok:raise SystemExit(1)


if __name__=='__main__':main()
