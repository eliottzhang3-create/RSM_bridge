"""Standard-library delivery checks; no production assets, models or GPU jobs."""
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
NAME='samsone356m_mesh_final_read_output_stage2'
PACKAGE=CODE/NAME
DELIVERY=CODE/'samsone356m_mesh_final_read_output'


def main():
    sys.path.insert(0,str(CODE))
    c=importlib.import_module(NAME+'.contract')
    parent=importlib.import_module('samsone356m_mesh_l14_28x2_stage2.contract')
    checks={}
    assert c.SCHEMA==469 and c.STAGE=='MESH_FINAL_READ_OUTPUT_STAGE2'
    assert c.ROUTE!=parent.ROUTE and c.TRACE==parent.TRACE
    assert c.DEFAULT_CHECKPOINT==parent.DEFAULT_CHECKPOINT
    assert 'formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt' in c.DEFAULT_CHECKPOINT
    assert c.DEFAULT_BASE_CHECKPOINT==parent.DEFAULT_BASE_CHECKPOINT and c.DEFAULT_DATA==parent.DEFAULT_DATA
    assert c.RECIPE['added_parameters']==33630 and c.RECIPE['output_projection_parameters']==4800
    assert (c.RECIPE['physical_layers'],c.RECIPE['logical_layers'],c.RECIPE['memory_slots'],c.RECIPE['router_count'])==(32,47,5,6)
    occupied=[]
    for p in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*469\b',p.read_text(encoding='utf-8'),re.M):occupied.append(p.parent.name)
    assert occupied==[NAME],occupied
    checks['source_architecture_and_unique_schema']='PASS'
    assert len(c.PEAKS)==6 and c.PEAKS['read_final']==6e-5 and c.DECAYS['read_final']==0
    g=c.geometry(272824);assert g==parent.geometry(272824)
    for role in parent.PEAKS:
        assert c.PEAKS[role]==parent.PEAKS[role] and c.DECAYS[role]==parent.DECAYS[role]
        for step in range(g['total_steps']+1):assert c.lr_at(step,g,role)==parent.lr_at(step,g,role)
    assert c.lr_at(0,g,'read_final')==1e-6 and c.lr_at(213,g,'read_final')==6e-5
    assert abs(c.lr_at(4263,g,'read_final')-6e-6)<1e-18
    assert c.RECIPE['final_read']['U_bias'] is False and c.OUTPUT_NORM_EPS==1e-5
    checks['six_groups_separate_final_read_lr_and_original_s2_schedule']='PASS'
    for name in ('data.py','initialization.py','native_text.py','native_preprocessing.py','train.py'):
        assert (PACKAGE/name).read_bytes()==(parent.PACKAGE/name).read_bytes(),name
    tests=[ROOT/'tests'/name for name in ('test_samsone356m_mesh_final_read_output.py',
        'samsone356m_mesh_final_read_output_cpu_worker.py','validate_samsone356m_mesh_final_read_output.py',
        'check_samsone356m_mesh_final_read_output_delivery.py')]
    wrapper=CODE/('run_'+NAME+'_3090.sh')
    files=[p for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [p for p in DELIVERY.glob('*') if p.is_file()]+tests+[wrapper]
    for p in files:
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix in ('.py','.sh'):
            assert p.read_bytes().endswith(b'\n'),p
            assert not any(line.rstrip(b'\r\n').endswith((b' ',b'\t')) for line in p.read_bytes().splitlines(keepends=True)),p
    assert 'read_final' in (PACKAGE/'model.py').read_text()
    assert 'finish_source_transfer' in (PACKAGE/'model.py').read_text()
    checks['inherited_data_native_frontend_and_training_loop']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    for path in (wrapper,PACKAGE/'run.sh'):
        assert b'\r' not in path.read_bytes(),path
        subprocess.run([bash,'-n',str(path)],check=True)
    for p in (PACKAGE/'README.md',DELIVERY/'README.md'):
        for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):
            subprocess.run([bash,'-n'],input=block,text=True,check=True)
    result=subprocess.run([bash,str(wrapper),'--check-args','--output-dir','/tmp/read output with spaces'],text=True,capture_output=True,check=True)
    for text in ('schema=469 stage=MESH_FINAL_READ_OUTPUT_STAGE2','source=Stage1_final23086_model_only',
        'norm=nonaffine_RMS_eps1e-5','physical32 logical47 slots5 routers6 params33630 U4800',
        'other_routers4e-5 read_final_W_b_U6e-5 six_named_groups','output_root=/tmp/read output with spaces',
        'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1'):
        assert text in result.stdout,text
    prefix='samsone356m_mesh_readout_s2_'
    assert prefix in (PACKAGE/'run.sh').read_text() and prefix in (PACKAGE/'staging.py').read_text()
    assert 'samsone356m_mesh_stage2_' not in (PACKAGE/'run.sh').read_text()
    checks['bash_preview_and_matching_owned_tmpfs_prefix']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text())['files']
    changed=[name for name,value in protected.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    assert not changed,changed
    report=json.loads((ROOT/'audit_reports/samsone356m_mesh_final_read_output_validation.json').read_text())['latest']
    assert report['status']=='PASS_LOCAL_CPU' and report['skipped']==0 and not report['selected_tests']
    assert report['source_stable_during_tests'] and not report['protected_changed']
    assert report['code_identity']==c.code_identity()
    for name,value in report['source_raw_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value,('changed since validation',name)
    checks['complete_cpu_gloo_validation_current_sources_and_old_source_protection']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text().splitlines()
    missing=[p for p in entries if not (ROOT/p).is_file() and p!='audit_reports/samsone356m_mesh_final_read_output_delivery.json']
    assert not missing,missing
    assert {p.relative_to(ROOT).as_posix() for p in files}.issubset(entries)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['sync_inventory_exists_and_not_ignored']='PASS'
    rm=json.loads((DELIVERY/'rm_before.json').read_text())
    if 'before_prepend' in rm:
        raw=(ROOT/'RM.md').read_bytes();before=rm['before_prepend'];n=before['bytes'];m=rm['entry_bytes']
        assert hashlib.sha256(raw[-n:]).hexdigest()==before['sha256']
        assert hashlib.sha256(raw[-n-m:-n]).hexdigest()==rm['entry_sha256']
        diff=subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,text=True,capture_output=True)
        assert diff.returncode==0,(diff.stdout,diff.stderr)
        checks['rm_prepend_preserves_all_prior_bytes']='PASS'
    evidence=dict(status='PASS_LOCAL_DELIVERY',checks=checks,protected_files=len(protected),protected_changed=changed,
        sync_paths=len(entries),code_identity=c.code_identity(),validation={k:report[k] for k in ('status','tests','skipped','seconds')},
        source_raw_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        preview=result.stdout,production_checkpoint='REMOTE_ONLY_NOT_READ',production_audio='REMOTE_ONLY_NOT_RUN',
        cuda_nccl='NOT_RUN',vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_mesh_final_read_output_delivery.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:evidence[k] for k in ('status','checks','protected_files','sync_paths')}))


if __name__=='__main__':main()
