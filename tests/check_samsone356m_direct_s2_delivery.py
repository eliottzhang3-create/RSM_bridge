"""Standard-library delivery/isolation checks; never reads production assets."""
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
DELIVERY=CODE/'samsone356m_direct_s2_ablation'
PACKAGES={'native':'samsone356m_nonloop_stage2_from_released',
          'loop':'samsone356m_loop_l14_28x2_stage2_from_released'}


def main():
    sys.path.insert(0,str(CODE))
    contracts={key:importlib.import_module(name+'.contract') for key,name in PACKAGES.items()}
    checks={}
    n,l=contracts['native'],contracts['loop']
    assert (n.SCHEMA,l.SCHEMA)==(467,468)
    assert len({n.ROUTE,l.ROUTE})==2 and n.STAGE!=l.STAGE
    assert n.TRACE==tuple(range(32))
    assert l.TRACE==tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32))
    assert n.RECIPE['logical_layers']==32 and l.RECIPE['logical_layers']==47
    assert all(c.RECIPE['added_parameters']==c.RECIPE['router_count']==c.RECIPE['memory_slots']==0 for c in contracts.values())
    schemas={value:[] for value in (467,468)}
    for p in CODE.glob('*/contract.py'):
        found=re.search(r'^SCHEMA\s*=\s*(\d+)',p.read_text(encoding='utf-8'),re.M)
        if found and int(found[1]) in schemas:schemas[int(found[1])].append(p.parent.name)
    assert schemas=={467:[PACKAGES['native']],468:[PACKAGES['loop']]},schemas
    checks['unique_route_schema_stage_and_32_47_traces']='PASS'
    parent=importlib.import_module('samsone356m_mesh_l14_28x2_stage2_from_released.contract')
    for c in contracts.values():
        assert c.DEFAULT_CHECKPOINT==parent.DEFAULT_CHECKPOINT and c.DEFAULT_DATA==parent.DEFAULT_DATA
        assert c.PUBLISHED_SHA256==parent.PUBLISHED_SHA256
        assert c.geometry(272824)==parent.geometry(272824)
        for role in c.PEAKS:
            assert c.PEAKS[role]==parent.PEAKS[role] and c.DECAYS[role]==parent.DECAYS[role]
        assert len(c.PEAKS)==4
    checks['same_release_s2_geometry_and_shared_lr_wd']='PASS'
    for key,name in PACKAGES.items():
        p=CODE/name
        other=PACKAGES['loop' if key=='native' else 'native']
        for f in p.glob('*.py'):
            source=f.read_text(encoding='utf-8');ast.parse(source,feature_version=(3,10))
            assert other not in source,(f,'cross-route production dependency')
            assert 'stage1_source' not in source and 'restore_stage1' not in source
        assert (p/'recurrent.py').exists()==(key=='loop')
        assert "samsone356m_nonloop_baseline/contract.py" not in (p/'contract.py').read_text(),key
        for file in ('data.py','initialization.py','native_text.py','native_preprocessing.py'):
            assert (p/file).read_bytes()==(parent.PACKAGE/file).read_bytes(),(key,file)
    def no_doc(path):
        node=ast.parse(path.read_text(encoding='utf-8'))
        if isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant):node.body.pop(0)
        return ast.dump(node,include_attributes=False)
    assert no_doc(n.PACKAGE/'train.py')==no_doc(l.PACKAGE/'train.py')
    for file in ('checkpoint.py','smoke.py'):
        assert (n.PACKAGE/file).read_bytes()==(l.PACKAGE/file).read_bytes()
    checks['isolated_modules_and_same_training_data_resume_algorithms']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    previews={}
    extra=[*DELIVERY.glob('*'),*(ROOT/'tests'/name for name in (
        'test_samsone356m_direct_s2_ablation.py','samsone356m_direct_s2_ablation_cpu_worker.py',
        'validate_samsone356m_direct_s2_ablation.py','check_samsone356m_direct_s2_delivery.py'))]
    new_sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in extra if p.is_file()}
    ast.parse(Path(__file__).read_text(encoding='utf-8'),feature_version=(3,10))
    for key,name in PACKAGES.items():
        paths=[*(CODE/name).rglob('*'),CODE/('run_'+name+'_3090.sh')]
        for p in paths:
            if not p.is_file() or '__pycache__' in p.parts:continue
            new_sources[p.relative_to(ROOT).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
            if p.suffix=='.sh':subprocess.run([bash,'-n',str(p)],check=True)
        script=CODE/('run_'+name+'_3090.sh')
        preview=subprocess.run([bash,str(script),'--check-args','--output-dir','/tmp/'+key+' with spaces'],text=True,capture_output=True,check=True)
        previews[key]=preview.stdout
        assert ('physical32 logical'+('32' if key=='native' else '47')+' slots0 routers0 params0') in preview.stdout
        assert 'projector3e-5 LM5e-5 four_named_groups' in preview.stdout
        assert 'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1' in preview.stdout
        assert 'output_root=/tmp/'+key+' with spaces' in preview.stdout
        prefix='samsone356m_nonloop_direct_s2_' if key=='native' else 'samsone356m_loop_direct_s2_'
        assert prefix in (CODE/name/'run.sh').read_text() and prefix in (CODE/name/'staging.py').read_text()
        for p in (CODE/name/'README.md',DELIVERY/'README.md'):
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):
                subprocess.run([bash,'-n'],input=block,text=True,check=True)
    checks['bash_readme_preview_and_owned_staging_prefixes']='PASS'
    parents=json.loads((DELIVERY/'parent_sources.json').read_text())['files']
    changed=[name for name,value in parents.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    assert not changed,changed
    checks['protected_old_sources']='PASS'
    validation={}
    for key in PACKAGES:
        report=json.loads((ROOT/'audit_reports'/('samsone356m_direct_s2_'+key+'_validation.json')).read_text())['latest']
        assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests'],key
        assert report['source_stable_during_tests'] and not report['protected_changed']
        for name,value in report['source_raw_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value,('changed after validation',name)
        assert report['code_identity']==contracts[key].code_identity()
        validation[key]={k:report[k] for k in ('status','schema','stage','tests','skipped','seconds','code_identity')}
    checks['both_complete_cpu_suites_and_current_sources']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text().splitlines()
    missing=[p for p in entries if not (ROOT/p).is_file() and p!='audit_reports/samsone356m_direct_s2_delivery.json']
    assert not missing,missing
    assert set(new_sources).issubset(entries),set(new_sources)-set(entries)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    # Whitespace for new files is checked directly; no broad diff through the
    # user's inaccessible temporary test trees or unrelated working changes.
    for p in [ROOT/name for name in new_sources if Path(name).suffix in ('.py','.sh')]:
        assert p.read_bytes().endswith(b'\n'),p
        if p.suffix=='.sh':assert b'\r' not in p.read_bytes(),p
    checks['sync_inventory_and_not_ignored']='PASS'
    rm=json.loads((DELIVERY/'rm_before.json').read_text())
    before=rm['before_prepend'];raw=(ROOT/'RM.md').read_bytes();size=before['bytes'];entry_size=rm['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==before['sha256'],'old RM bytes changed'
    assert hashlib.sha256(raw[-size-entry_size:-size]).hexdigest()==rm['entry_sha256'],'new RM entry changed'
    diff=subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,text=True,capture_output=True)
    assert diff.returncode==0,(diff.stdout,diff.stderr)
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation=validation,protected_files=len(parents),
        protected_changed=changed,sync_paths=len(entries),preview=previews,new_source_raw_sha256=new_sources,
        rm_history_bytes_preserved=True,rm_before=before,git_rm_diff_check='PASS',
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_direct_s2_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}))


if __name__=='__main__':main()
