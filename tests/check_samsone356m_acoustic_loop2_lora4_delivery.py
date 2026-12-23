"""Stdlib-only final delivery checks; no assets, GPU or submissions."""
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
from build_samsone356m_acoustic_loop2_lora4 import NAME,PARENT,SOURCE,PACKAGE,DELIVERY,WRAPPER,PREFIX

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    c=importlib.import_module(NAME+'.contract');parent=importlib.import_module(PARENT+'.contract');old=importlib.import_module(SOURCE+'.contract');checks={}
    occupied=[p.parent.name for p in PACKAGE.parent.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*501\b',p.read_text(encoding='utf-8'),re.M)]
    assert occupied==[NAME],occupied
    assert c.TRACE==parent.TRACE==old.TRACE and (c.CORE_START,c.CORE_STOP,c.LOGICAL_LAYERS)==(13,28,47)
    assert (c.RECIPE['epochs'],c.RECIPE['memory_slots'],c.RECIPE['router_count'],c.RECIPE['added_parameters'])==(2,5,6,373854)
    assert c.ACOUSTIC==parent.ACOUSTIC and c.RECIPE['lora'] is False and not (PACKAGE/'lora.py').exists()
    assert c.RECIPE['text_epochs']==[3,4] and c.TEXT_EPOCHS==(3,4)
    assert c.DEFAULT_CHECKPOINT.endswith('/formal_20261223_002652361309614/formal/checkpoints/model--step-4264.ckpt')
    spec=json.loads((PACKAGE/'source_contract_495.json').read_text(encoding='utf-8'))
    assert (spec['schema'],spec['route'],spec['stage'],spec['recipe'],spec['code'])==(old.SCHEMA,old.ROUTE,old.STAGE,old.RECIPE,old.code_identity())
    g=c.geometry(272824);assert (g['steps_per_epoch'],g['total_steps'],g['warmup_steps'])==(2132,4264,214)
    for role in c.PEAKS:
        for i in range(g['total_steps']):
            value=c.lr_at(i,g,role);assert value>=0
        peak=4e-5 if role=='router' else 8e-5 if role.startswith('acoustic') else 2e-5 if role.startswith('core') else 1e-5
        assert c.lr_at(0,g,role)==1e-6 and abs(c.lr_at(213,g,role)-peak)<1e-16
        assert abs(c.lr_at(4263,g,role)-peak*.1)<1e-16
    assert len(c.PEAKS)==9 and 'lora' not in c.PEAKS
    checks['unique501_source495_exact_e3e4_no_lora_and_four_lr_curves']='PASS'
    for n in ('acoustic.py','frontend.py','option_spans.py','native_text.py','native_preprocessing.py'):
        assert (PACKAGE/n).read_bytes()==(parent.PACKAGE/n).read_bytes(),n
    for p in (parent.PACKAGE/'assets').rglob('*'):
        if p.is_file():assert p.read_bytes()==(PACKAGE/p.relative_to(parent.PACKAGE)).read_bytes(),p
    expected=(parent.PACKAGE/'staging.py').read_text(encoding='utf-8').replace('samsone356m_acoustic_qnorm_s2_',PREFIX)
    assert (PACKAGE/'staging.py').read_text(encoding='utf-8')==expected
    train=(PACKAGE/'train.py').read_text(encoding='utf-8')
    assert train.index('stager.thread.join()')<train.index('model, instance, model_audit = collective')
    assert 'phaseB_node_smoke.json' not in train and 'dataset.local=stage_root is not None' in train
    assert 'set_phase' not in train and 'text_epoch(current_epoch)' in train
    loader=(PACKAGE/'initialization.py').read_text(encoding='utf-8')
    assert loader.index('model.float()')<loader.index("native={'audio_lm.'")<loader.index('core=install(')
    assert 'install_lora' not in loader
    cp=(PACKAGE/'checkpoint.py').read_text(encoding='utf-8');smoke=(PACKAGE/'smoke.py').read_text(encoding='utf-8')
    assert 'return cpu_snapshot({' in cp and 'phaseA' not in cp
    for text in ('checkpoint.payload(', 'checkpoint.validate(', 'checkpoint.save(', 'torch.load('):assert text in smoke
    checks['original_acoustic_audio_query_paths_assets_copy_and_safe_initialization']='PASS'
    revision=json.loads((DELIVERY/'revision_e3e4_before.json').read_text(encoding='utf-8'))
    preserved=['acoustic.py','frontend.py','option_spans.py','native_text.py','native_preprocessing.py','staging.py','source_contract_495.json']
    preserved += [p.relative_to(PACKAGE).as_posix() for p in (PACKAGE/'assets').rglob('*') if p.is_file()]
    for name in preserved:
        path=PACKAGE/name;key=path.relative_to(ROOT).as_posix()
        assert hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==revision['files'][key],name
    checks['in_place_revision_preserves_original_acoustic_staging_assets_and_source_contract']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';sources={}
    paths=[*PACKAGE.rglob('*'),*DELIVERY.glob('*'),WRAPPER,*ROOT.glob('tests/*samsone356m_acoustic_loop2_lora4*.py')]
    for p in paths:
        if not p.is_file() or '__pycache__' in p.parts:continue
        sources[p.relative_to(ROOT).as_posix()]=sha(p)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix=='.sh':
            assert b'\r' not in p.read_bytes(),p
            subprocess.run([bash,'-n',str(p)],check=True)
        if p.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    preview=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/LoRA four epochs with spaces'],capture_output=True,text=True,check=True).stdout
    for value in ('schema=501','epochs2','LoRA_disabled','text_epochs=3,4','acoustic1e-6/8e-5/8e-6','routers1e-6/4e-5/4e-6',
            'nine_named_groups','stage_all_before_training','cpus=64 memory=256G gpus=8 nodes=1',c.DEFAULT_CHECKPOINT,'output_root=/tmp/LoRA four epochs with spaces'):
        assert value in preview,(value,preview)
    checks['python310_ast_readme_bash_actual_spaced_preview_resources']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    checks['all_existing_sources_unchanged']='PASS'
    report=json.loads((ROOT/'audit_reports/samsone356m_acoustic_loop2_lora4_validation.json').read_text(encoding='utf-8'))['latest']
    assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests']
    assert report['source_stable_during_tests'] and not report['protected_changed'] and report['code_identity']==c.code_identity()
    for n,h in report['source_raw_sha256'].items():assert sha(ROOT/n)==h,('changed after tests',n)
    checks['full_cpu_gloo_suite_matches_current_source']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines();assert len(entries)==len(set(entries))
    assert set(sources).issubset(entries) and set(protected).issubset(entries)
    deleted='code/RSmol/'+NAME+'/lora.py'
    assert deleted in entries and not (ROOT/deleted).exists()
    missing=[n for n in entries if not (ROOT/n).is_file() and n not in (deleted,'audit_reports/samsone356m_acoustic_loop2_lora4_delivery.json')];assert not missing,missing
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',capture_output=True,text=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['sync_inventory_complete_not_ignored']='PASS'
    metadata=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes();size=metadata['before_prepend']['bytes'];entry=metadata['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==metadata['before_prepend']['sha256']
    assert hashlib.sha256(raw[-size-entry:-size]).hexdigest()==metadata['entry_sha256']
    subprocess.run(['git','diff','--check','--','RM.md'],check=True,cwd=ROOT)
    checks['latest_rm_history_bytes_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,protected_files=len(protected),sync_paths=len(entries),preview=preview,
        source_raw_sha256=sources,validation={k:report[k] for k in ('status','tests','skipped','seconds','code_identity')},
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_acoustic_loop2_lora4_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}),flush=True)

if __name__=='__main__':main()
