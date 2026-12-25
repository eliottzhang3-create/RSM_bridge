"""Stdlib-only two-range identity, source protection, docs and submission checks."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from build_samsone356m_repool_range214 import ROOT,CODE,NAMES,DELIVERY,PARENT,RELEASE
sys.path.insert(0,str(CODE))

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parent=importlib.import_module(PARENT+'.contract');checks={};sources={};reports={}
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    normalized={}
    for start in (10,5):
        package=CODE/NAMES[start];c=importlib.import_module(NAMES[start]+'.contract');schema=520 if start==10 else 521
        occupied=[p.parent.name for p in CODE.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*'+str(schema)+r'\b',p.read_text(encoding='utf-8'),re.M)]
        assert occupied==[NAMES[start]]
        assert (c.CORE_START,c.CORE_STOP,c.LOGICAL_LAYERS,c.EPOCHS,c.TEXT_EPOCHS,c.PREPARE_STEPS)==(start-1,28,61-start,2,(1,2),214)
        assert c.TRACE==tuple(range(start-1))+tuple(range(start-1,28))*2+tuple(range(28,32))
        assert c.RECIPE['core_indices']==list(range(start-1,28)) and c.RECIPE['layer_trace']==list(c.TRACE)
        assert c.RECIPE['repool']==parent.SOURCE_CONTRACT['recipe']['repool'] and c.RECIPE['added_parameters']==1493995
        assert c.RECIPE['lora'] is False and c.PEAKS==parent.PHASE1_PEAKS and len(c.PEAKS)==11
        assert c.DEFAULT_CHECKPOINT.endswith('/models/Samsone/samsone_356m_model_bf16.ckpt')
        assert not (package/'source_contract_505_step214.json').exists()
        g=c.geometry(272824);og=parent.geometry(272824)
        assert (g['steps_per_epoch'],g['total_steps'],g['prepare_steps'],g['warmup_steps'])==(2132,4264,214,214)
        assert g['checkpoint_steps']==[214,1000,2000,2132,3000,4000,4264]
        for role in c.PEAKS:
            for i in range(4264):assert c.lr_at(i,g,role)==parent.lr_in_phase(i,og,role,1)
        for name in ('repool.py','frontend.py','query_spans.py','option_spans.py','native_text.py','native_preprocessing.py'):
            assert (package/name).read_bytes()==(CODE/PARENT/name).read_bytes(),(start,name)
        assert (package/'initialization.py').read_bytes()==(CODE/RELEASE/'initialization.py').read_bytes()
        for p in (CODE/PARENT/'assets').rglob('*'):
            if p.is_file():assert p.read_bytes()==(package/p.relative_to(CODE/PARENT)).read_bytes()
        for name in ('train.py','checkpoint.py','smoke.py','preflight.py'):
            assert (package/name).read_bytes()==(ROOT/'tests/repool_range214_templates'/name).read_bytes(),(start,name)
        code=(package/'train.py').read_text(encoding='utf-8')
        assert code.index('stager.thread.join()')<code.index('model, instance, model_audit = collective')
        assert "checkpoint.model_digest(model)!=before" in code and "publish('formal',0)" in code
        assert 'reset_for_formal' in code and "optimizer_cycles=2" in code and 'start_phase2' not in code
        prefix=f'samsone356m_repool_v2a_l{start}_28_'
        assert (package/'staging.py').read_text(encoding='utf-8')==(CODE/PARENT/'staging.py').read_text(encoding='utf-8').replace('samsone356m_repool_qo_joint4_v2a_',prefix)
        wrapper=CODE/('run_'+NAMES[start]+'_3090.sh')
        preview=subprocess.run([bash,str(wrapper),'--check-args','--output-dir','/tmp/range with spaces'],capture_output=True,text=True,check=True).stdout
        for word in (f'schema={schema}',f'L{start}-28x2',f'logical{61-start}','formal_epochs2','prepare=214_actual_updates_original_E1_schedule_prefix','physical_updates4478','final_step4264','no_E3_E4','cpus=64 memory=256G gpus=8 nodes=1',c.DEFAULT_CHECKPOINT,'output_root=/tmp/range with spaces'):assert word in preview,(start,word,preview)
        report=json.loads((ROOT/f'audit_reports/samsone356m_repool_l{start}_28_prep214_validation.json').read_text(encoding='utf-8'))['latest']
        assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests']
        assert report['source_stable_during_tests'] and not report['protected_changed'] and report['code_identity']==c.code_identity()
        for name,h in report['source_raw_sha256'].items():assert sha(ROOT/name)==h,('changed after tests',name)
        reports[str(start)]={k:report[k] for k in ('status','tests','skipped','seconds','code_identity')}
        normalized[start]=dict(schema=c.SCHEMA,core_start=c.CORE_START,logical_layers=c.LOGICAL_LAYERS,route=c.ROUTE)
        paths=[*package.rglob('*'),wrapper]
        for p in paths:
            if p.is_file() and '__pycache__' not in p.parts:sources[p.relative_to(ROOT).as_posix()]=sha(p)
    checks['two_unique_ranges_exact_own214_reset_two_epochs_and_original_phase1_lrs']='PASS'
    for p in [*DELIVERY.glob('*'),*ROOT.glob('tests/*samsone356m_repool_range214*.py'),*ROOT.glob('tests/repool_range214_templates/*.py')]:
        if p.is_file():sources[p.relative_to(ROOT).as_posix()]=sha(p)
    for name in sources:
        p=ROOT/name
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix=='.sh':
            assert b'\r' not in p.read_bytes()
            subprocess.run([bash,'-n',str(p)],check=True)
        if p.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    checks['all_python310_bash_docs_and_actual_zero_submit_previews']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    updates=json.loads((DELIVERY/'concurrent_updates.json').read_text(encoding='utf-8'))['files'] if (DELIVERY/'concurrent_updates.json').exists() else {}
    for name,v in updates.items():
        assert protected[name]==v['original_sha256'];protected[name]=v['current_sha256']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    checks['reference_sources_preserved_with_explicit_external_update_receipts']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries)) and set(sources).issubset(entries)
    # Source protection inventory is read-only evidence. Do not stage unrelated
    # concurrent T1/T2/T3/T4 edits merely because they were observed in the guard.
    assert not any('samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8/' in n for n in entries)
    assert not any(n in entries for n in updates)
    assert all((ROOT/n).is_file() for n in entries if n!='audit_reports/samsone356m_repool_range214_delivery.json')
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',capture_output=True,text=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    meta=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes();size=meta['before_prepend']['bytes'];length=meta['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==meta['before_prepend']['sha256']
    assert hashlib.sha256(raw[-size-length:-size]).hexdigest()==meta['entry_sha256']
    subprocess.run(['git','diff','--check','--','RM.md'],check=True,cwd=ROOT)
    checks['complete_sync_inventory_and_rm_history_bytes_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation=reports,variants=normalized,protected_files=len(protected),documented_external_updates=updates,sync_paths=len(entries),source_raw_sha256=sources,production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_repool_range214_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths','validation')}),flush=True)

if __name__=='__main__':main()
