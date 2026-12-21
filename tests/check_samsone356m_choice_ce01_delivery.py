"""Final stdlib checks for two isolated, locally validated training deliveries."""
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

ROOT=Path(__file__).resolve().parents[1];CODE=ROOT/'code/RSmol';INDEX=CODE/'samsone356m_choice_ce01'
VARIANTS={'baseline':'samsone356m_nonloop_stage2_from_released_choice_ce01',
          'mesh':'samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01'}
TEST_FILES=('build_samsone356m_choice_ce01.py','samsone356m_choice_ce01_options_template.py',
    'samsone356m_choice_ce01_loss_template.py','samsone356m_choice_ce01_fixture.py',
    'samsone356m_choice_ce01_cpu_worker.py','test_samsone356m_choice_ce01.py',
    'test_samsone356m_choice_ce01_cross.py','validate_samsone356m_choice_ce01.py',
    'check_samsone356m_choice_ce01_delivery.py')
REPORT=ROOT/'audit_reports/samsone356m_choice_ce01_delivery.json'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def require_run(variant,selected,expected_tests):
    report=json.loads((ROOT/f'audit_reports/samsone356m_choice_ce01_{variant}_validation.json').read_text(encoding='utf-8'))
    matching=[r for r in report['validation_runs'] if r['selected_tests']==[selected]]
    assert matching,('missing complete validation',variant,selected)
    run=matching[-1]
    assert run['status']=='PASS_LOCAL_CPU' and run['tests']==expected_tests and run['skipped']==0
    assert all(run['gates'].values()) and not run['protected_changed']
    for name,value in run['source_sha256'].items():assert sha(ROOT/name)==value,('changed since validation',name)
    contract=importlib.import_module(VARIANTS[variant]+'.contract')
    assert run['code_identity']==contract.code_identity()
    return {key:run[key] for key in ('status','tests','skipped','seconds','code_identity')}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--write-sync',action='store_true');args=p.parse_args()
    sys.path.insert(0,str(CODE));checks={};contracts={};files=set()
    for variant,name in VARIANTS.items():
        c=importlib.import_module(name+'.contract');contracts[variant]=c
        old=importlib.import_module(name.removesuffix('_choice_ce01')+'.contract')
        assert (c.SCHEMA,c.STAGE)==((473,'NONLOOP_DIRECT_S2_CHOICE_CE01') if variant=='baseline' else (474,'MESH_R2M5_DIRECT_S2_CHOICE_CE01'))
        occupied=[path.parent.name for path in CODE.glob('*/contract.py')
            if re.search(r'^SCHEMA\s*=\s*'+str(c.SCHEMA)+r'\b',path.read_text(encoding='utf-8'),re.M)]
        assert occupied==[name],occupied
        assert c.DEFAULT_DATA==old.DEFAULT_DATA and c.DEFAULT_CHECKPOINT==old.DEFAULT_CHECKPOINT
        assert c.PUBLISHED_SHA256==old.PUBLISHED_SHA256 and c.CHOICE_WEIGHT==.1
        assert c.RECIPE['added_parameters']==(0 if variant=='baseline' else 28830)
        assert c.RECIPE['logical_layers']==(32 if variant=='baseline' else 47)
        assert c.RECIPE['memory_slots']==(0 if variant=='baseline' else 5)
        assert c.RECIPE['router_count']==(0 if variant=='baseline' else 6)
        assert c.TRACE==old.TRACE and c.geometry(272824)==old.geometry(272824)
        for i in range(4265):assert c.lrs_at(i,c.geometry(272824))==old.lrs_at(i,old.geometry(272824))
        for filename in ('initialization.py','native_text.py','native_preprocessing.py'):
            assert (c.PACKAGE/filename).read_bytes()==(old.PACKAGE/filename).read_bytes(),filename
        if variant=='mesh':
            assert c.ROUTER_INIT_BIAS==old.ROUTER_INIT_BIAS
            assert (c.PACKAGE/'recurrent.py').read_bytes()==(old.PACKAGE/'recurrent.py').read_bytes()
        for n in ('options','loss'):
            assert (c.PACKAGE/(n+'.py')).read_bytes()==(ROOT/'tests'/f'samsone356m_choice_ce01_{n}_template.py').read_bytes()
        files.update(path for path in c.PACKAGE.rglob('*') if path.is_file() and '__pycache__' not in path.parts)
        files.add(CODE/('run_'+name+'_3090.sh'))
    assert contracts['baseline'].ROUTE!=contracts['mesh'].ROUTE
    checks['two_unique_architectures_and_original_training_recipes']='PASS'
    evidence={variant:require_run(variant,'test_samsone356m_choice_ce01.'+('BaselineTests' if variant=='baseline' else 'MeshTests'),13) for variant in VARIANTS}
    evidence['cross']=require_run('baseline','test_samsone356m_choice_ce01_cross.CrossTests',5)
    checks['31_current_source_cpu_gloo_tests_zero_skips']='PASS'
    protected=json.loads((INDEX/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,value in protected.items() if not (ROOT/name).is_file() or sha(ROOT/name)!=value]
    assert not changed,changed
    checks['old_training_eval_and_shared_sources_unchanged']='PASS'
    files.update(ROOT/'tests'/name for name in TEST_FILES)
    files.update(path for path in INDEX.glob('*') if path.is_file())
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';previews={}
    for path in files:
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
        if path.suffix=='.sh':
            assert b'\r' not in path.read_bytes(),path
            subprocess.run([bash,'-n',str(path)],check=True)
        if path.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',path.read_text(encoding='utf-8'),re.S):
                subprocess.run([bash,'-n'],input=block,text=True,check=True)
    for variant,name in VARIANTS.items():
        wrapper=CODE/('run_'+name+'_3090.sh');prefix='samsone356m_choice01_'+variant+'_'
        for filename in ('run.sh','staging.py'):assert prefix in (CODE/name/filename).read_text(encoding='utf-8')
        result=subprocess.run([bash,str(wrapper),'--check-args','--output-dir','/tmp/choice '+variant+' with spaces'],text=True,capture_output=True,check=True)
        for item in ('loss=gen+0.1choice','choice_target=explicit_gold_letter_at_first_target_prev_logit',
                'gpus=8 nodes=1','micro4 GA4','sealed_S2','output_root=/tmp/choice '+variant+' with spaces'):
            assert item in result.stdout,item
        previews[variant]=result.stdout
    checks['python310_bash_readmes_and_separate_launchers_tmpfs']='PASS'
    expected={path.relative_to(ROOT).as_posix() for path in files}|{'RM.md',REPORT.relative_to(ROOT).as_posix()}
    expected.update('audit_reports/samsone356m_choice_ce01_'+v+'_validation.json' for v in VARIANTS)
    # Existing manifests contain the transitive original native/data/audio
    # dependencies and fixture helpers required by the copied implementations.
    for source in ('samsone356m_direct_s2_ablation','samsone356m_mesh_l14_28x2_stage2_from_released'):
        expected.update((CODE/source/'sync_files.txt').read_text(encoding='utf-8').splitlines())
    expected.add((INDEX/'sync_files.txt').relative_to(ROOT).as_posix())
    assert all(expected)
    if args.write_sync:(INDEX/'sync_files.txt').write_text('\n'.join(sorted(expected))+'\n',encoding='utf-8',newline='\n')
    listed=(INDEX/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert listed==sorted(expected),('sync inventory differs',sorted(expected-set(listed)))
    missing=[name for name in listed if not (ROOT/name).is_file() and ROOT/name!=REPORT]
    assert not missing,missing
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(listed)+'\n',cwd=ROOT,text=True,capture_output=True)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['complete_sync_inventory_exists_not_gitignored']='PASS'
    rm=json.loads((INDEX/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(raw[-rm['bytes']:]).hexdigest()==rm['sha256']
    if 'before_prepend' in rm:
        old=rm['before_prepend'];n=old['bytes'];m=rm['entry_bytes']
        assert hashlib.sha256(raw[-n:]).hexdigest()==old['sha256']
        assert hashlib.sha256(raw[-n-m:-n]).hexdigest()==rm['entry_sha256']
        checks['rm_prepend_keeps_all_original_and_concurrent_bytes']='PASS'
    report=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation=evidence,
        protected_files=len(protected),protected_changed=changed,sync_paths=len(listed),preview=previews,
        code_identity={v:c.code_identity() for v,c in contracts.items()},
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)},
        production_weights='REMOTE_ONLY_NOT_READ',production_audio='REMOTE_ONLY_NOT_RUN',
        cuda_nccl='NOT_RUN',vc='NOT_SUBMITTED')
    REPORT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:report[k] for k in ('status','checks','protected_files','sync_paths')},ensure_ascii=False))


if __name__=='__main__':main()
