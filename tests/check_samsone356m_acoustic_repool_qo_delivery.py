"""Stdlib-only delivery verification and zero-submit command preview."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from build_samsone356m_acoustic_repool_qo import ROOT,NAME,PARENT,SOURCE,PACKAGE,DELIVERY,WRAPPER,PREFIX
sys.path.insert(0,str(ROOT/'code/RSmol'))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    c=importlib.import_module(NAME+'.contract');p=importlib.import_module(PARENT+'.contract');source=importlib.import_module(SOURCE+'.contract');checks={}
    occupied=[x.parent.name for x in PACKAGE.parent.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*502\b',x.read_text(encoding='utf-8'),re.M)]
    assert occupied==[NAME],occupied
    assert c.TRACE==p.TRACE==source.TRACE and c.RECIPE['epochs']==2 and c.RECIPE['text_epochs']==[3,4]
    assert (c.CORE_START,c.CORE_STOP,c.LOGICAL_LAYERS,c.RECIPE['memory_slots'],c.RECIPE['router_count'])==(13,28,47,5,6)
    assert c.RECIPE['added_parameters']==1493983 and c.REPOOL['parameters']==1465153 and c.REPOOL['projector_parameters']==1292160
    assert c.REPOOL['gamma_logit_init']==-2 and c.REPOOL['heads']==4 and c.REPOOL['head_dim']==32
    assert c.REPOOL['temperature']==1 and c.REPOOL['question_weight']==.5 and c.REPOOL['query_chunk']==32
    assert c.RECIPE['lora'] is False and not (PACKAGE/'acoustic.py').exists() and not (PACKAGE/'lora.py').exists()
    assert c.DEFAULT_CHECKPOINT==p.DEFAULT_CHECKPOINT and len(c.PEAKS)==11
    g=c.geometry(272824);assert (g['steps_per_epoch'],g['total_steps'],g['warmup_steps'])==(2132,4264,214)
    for role in c.PEAKS:
        peak=4e-5 if role=='router' or role.startswith('repool_projector') else 8e-5 if role.startswith('repool') else 2e-5 if role.startswith('core') else 1e-5
        assert c.lr_at(0,g,role)==1e-6 and abs(c.lr_at(213,g,role)-peak)<1e-16 and abs(c.lr_at(4263,g,role)-peak*.1)<1e-16
    spec=json.loads((PACKAGE/'source_contract_495.json').read_text(encoding='utf-8'))
    assert (spec['schema'],spec['route'],spec['stage'],spec['recipe'],spec['code'])==(source.SCHEMA,source.ROUTE,source.STAGE,source.RECIPE,source.code_identity())
    checks['unique502_source495_copied_P2_sigmoid_minus2_exact_e3e4_and_lrs']='PASS'
    for n in ('epoch_views.py','option_spans.py','native_text.py','native_preprocessing.py','source_contract_495.json','checkpoint.py','smoke.py'):
        assert (PACKAGE/n).read_bytes()==(p.PACKAGE/n).read_bytes(),n
    for x in (p.PACKAGE/'assets').rglob('*'):
        if x.is_file():assert x.read_bytes()==(PACKAGE/x.relative_to(p.PACKAGE)).read_bytes(),x
    expected=(p.PACKAGE/'staging.py').read_text(encoding='utf-8').replace('samsone356m_acoustic_loop2_lora4_',PREFIX)
    assert (PACKAGE/'staging.py').read_text(encoding='utf-8')==expected
    training=(PACKAGE/'train.py').read_text(encoding='utf-8')
    assert training.index('stager.thread.join()')<training.index('model, instance, model_audit = collective')
    assert 'dataset.local=stage_root is not None' in training and 'repool_gradient_l2' in training
    loader=(PACKAGE/'initialization.py').read_text(encoding='utf-8')
    assert loader.index('model.float()')<loader.index("native={'audio_lm.'")<loader.index('core=install(')
    assert 'core=install(model.text_model.model,model.projector)' in loader and 'P2 copy differs' in loader
    checks['original_views_assets_safe_load_cpu_snapshot_smoke_and_staging_preserved']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    checks['parent_and_all_existing_protected_sources_unchanged']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';paths=[*PACKAGE.rglob('*'),*DELIVERY.glob('*'),WRAPPER,*ROOT.glob('tests/*samsone356m_acoustic_repool_qo*.py')];sources={}
    for x in paths:
        if not x.is_file() or '__pycache__' in x.parts:continue
        sources[x.relative_to(ROOT).as_posix()]=sha(x)
        if x.suffix=='.py':ast.parse(x.read_text(encoding='utf-8'),feature_version=(3,10))
        if x.suffix=='.sh':
            assert b'\r' not in x.read_bytes(),x
            subprocess.run([bash,'-n',str(x)],check=True)
        if x.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',x.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    preview=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/repool with spaces'],capture_output=True,text=True,check=True).stdout
    for value in ('schema=502','text_epochs=3,4','raw1500','local30','sigmoidGammaLogitInitMinus2','independentP2','LoRA_disabled','epochs2',
            'P21e-6/4e-5/4e-6','repool1e-6/8e-5/8e-6','eleven_named_groups','stage_all_before_training','cpus=64 memory=256G gpus=8 nodes=1',
            c.DEFAULT_CHECKPOINT,'output_root=/tmp/repool with spaces'):assert value in preview,(value,preview)
    checks['python310_lf_bash_docs_real_spaced_preview_zero_submit']='PASS'
    validation=json.loads((ROOT/'audit_reports/samsone356m_acoustic_repool_qo_validation.json').read_text(encoding='utf-8'))['latest']
    assert validation['status']=='PASS_LOCAL_CPU' and validation['skipped']==0 and not validation['selected_tests']
    assert validation['source_stable_during_tests'] and not validation['protected_changed'] and validation['code_identity']==c.code_identity()
    for name,h in validation['source_raw_sha256'].items():assert sha(ROOT/name)==h,('changed after validation',name)
    checks['full_local_suite_matches_current_sources']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries)) and set(sources).issubset(entries) and set(protected).issubset(entries)
    assert not [n for n in entries if not (ROOT/n).is_file() and n!='audit_reports/samsone356m_acoustic_repool_qo_delivery.json']
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',capture_output=True,text=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    metadata=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes();size=metadata['before_prepend']['bytes'];entry=metadata['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==metadata['before_prepend']['sha256']
    assert hashlib.sha256(raw[-size-entry:-size]).hexdigest()==metadata['entry_sha256']
    subprocess.run(['git','diff','--check','--','RM.md'],check=True,cwd=ROOT)
    checks['sync_inventory_and_preserved_rm_history']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,protected_files=len(protected),sync_paths=len(entries),preview=preview,
        source_raw_sha256=sources,validation={k:validation[k] for k in ('status','tests','skipped','seconds','code_identity')},
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_acoustic_repool_qo_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}),flush=True)


if __name__=='__main__':main()
