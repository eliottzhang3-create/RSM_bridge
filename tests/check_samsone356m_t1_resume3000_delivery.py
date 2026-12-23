"""Stdlib delivery invariants and real Bash preview; no weights or submissions."""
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
sys.path[:0]=[str(ROOT/'tests'),str(ROOT/'code/RSmol')]
from build_samsone356m_t1_resume3000 import NAME,SOURCE,PACKAGE,DELIVERY,WRAPPER,PREFIX,SCHEMA,STAGE


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    c=importlib.import_module(NAME+'.contract');old=importlib.import_module(SOURCE+'.contract');checks={}
    occupied=[p.parent.name for p in PACKAGE.parent.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*499\b',p.read_text(encoding='utf-8'),re.M)]
    assert occupied==[NAME],occupied
    assert (c.SCHEMA,c.STAGE,c.SOURCE_STEP)==(SCHEMA,STAGE,3000)
    assert c.TRACE==old.TRACE==tuple(range(32))
    assert (c.RECIPE['loops'],c.RECIPE['memory_slots'],c.RECIPE['router_count'],c.RECIPE['added_parameters'])==(1,0,0,0)
    for k in c.RECIPE.keys()-{'text_view_policy','experiment_id','route','initialization','staging'}:assert c.RECIPE[k]==old.RECIPE[k],k
    for i in range(4265):assert c.lrs_at(i,c.geometry(272824))==old.lrs_at(i,old.geometry(272824))
    g=c.geometry(272824);assert c.cursor(3000,g)==(1,868) and g['total_steps']-3000==1264
    assert 2*g['rows']-(g['rows']+868*128)==161720
    source=json.loads((PACKAGE/'source_contract_491.json').read_text(encoding='utf-8'))
    assert (source['schema'],source['stage'],source['route'],source['recipe'],source['code'])==(old.SCHEMA,old.STAGE,old.ROUTE,old.RECIPE,old.code_identity())
    assert source['step']==3000 and c.DEFAULT_SOURCE.endswith('formal_20261222_145903033622755/formal/checkpoints/model--step-3000.ckpt')
    checks['unique499_native32_exact491_source_and_all_lr_geometry']='PASS'
    for n in ('model.py','initialization.py','optimization.py','native_text.py','native_preprocessing.py'):
        assert (PACKAGE/n).read_bytes()==(old.PACKAGE/n).read_bytes(),n
    for p in (old.PACKAGE/'assets').rglob('*'):
        if p.is_file():assert p.read_bytes()==(PACKAGE/p.relative_to(old.PACKAGE)).read_bytes(),p
    assert (PACKAGE/'staging.py').read_text(encoding='utf-8')==(old.PACKAGE/'staging.py').read_text(encoding='utf-8').replace('samsone356m_t1_s2_',PREFIX)
    train=(PACKAGE/'train.py').read_text(encoding='utf-8')
    assert train.index('stager.thread.join()')<train.index('model, instance, model_audit = collective')<train.index('optimizer = build_optimizer')
    assert 'dataset.local=stage_root is not None' in train and 'transition.load_source' in train
    assert "source_step=config['source_step']" in train and 'complete_continuation_coverage' in train
    views=(PACKAGE/'epoch_views.py').read_text(encoding='utf-8')
    assert 'def permutation(' not in views and 'new_to_old=[0,1,2,3]' in views
    checks['original_models_assets_and_raw_copy_preserved_staging_gate_before_training']='PASS'
    paths=[*PACKAGE.rglob('*'),*DELIVERY.glob('*'),WRAPPER,*ROOT.glob('tests/*samsone356m_t1_resume3000*.py')]
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';sources={}
    for p in paths:
        if not p.is_file() or '__pycache__' in p.parts:continue
        sources[p.relative_to(ROOT).as_posix()]=sha(p)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix=='.sh':
            assert b'\r' not in p.read_bytes(),p
            subprocess.run([bash,'-n',str(p)],check=True)
        if p.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    preview=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/T1 continuation with spaces'],capture_output=True,text=True,check=True).stdout
    for value in ('schema=499','source_step=3000','continuation_options=original','preserve_Adam_LR_RNG_cursor stage_all_before_training',
            'cpus=64 memory=256G gpus=8 nodes=1','GBS128 micro4 GA4',c.DEFAULT_SOURCE,'output_root=/tmp/T1 continuation with spaces'):
        assert value in preview,(value,preview)
    checks['python310_ast_bash_readmes_and_actual_spaced_preview']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    checks['existing616_sources_preserved']='PASS'
    report=json.loads((ROOT/'audit_reports/samsone356m_t1_resume3000_validation.json').read_text(encoding='utf-8'))['latest']
    assert report['status']=='PASS_LOCAL_CPU' and not report['selected_tests'] and not report['skipped']
    assert report['source_stable_during_tests'] and not report['protected_changed']
    assert report['code_identity']==c.code_identity()
    for n,h in report['source_raw_sha256'].items():assert sha(ROOT/n)==h,('changed after tests',n)
    checks['complete_cpu_gloo_suite_matches_current_code']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries))
    assert set(sources).issubset(entries) and set(protected).issubset(entries)
    missing=[n for n in entries if not (ROOT/n).is_file() and n!='audit_reports/samsone356m_t1_resume3000_delivery.json'];assert not missing,missing
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',capture_output=True,text=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['sync_files_complete_not_ignored']='PASS'
    metadata=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes();size=metadata['before_prepend']['bytes'];entry=metadata['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==metadata['before_prepend']['sha256']
    assert hashlib.sha256(raw[-size-entry:-size]).hexdigest()==metadata['entry_sha256']
    subprocess.run(['git','diff','--check','--','RM.md'],check=True,cwd=ROOT)
    checks['latest_rm_history_bytes_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,protected_files=len(protected),sync_paths=len(entries),preview=preview,
        validation={k:report[k] for k in ('status','tests','skipped','seconds','code_identity')},source_raw_sha256=sources,
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_t1_resume3000_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}),flush=True)


if __name__=='__main__':main()
