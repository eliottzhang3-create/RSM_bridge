"""Final static checks for the L10-only constant preparation LR correction."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from build_samsone356m_repool_range214 import ROOT,CODE,NAMES,DELIVERY
sys.path.insert(0,str(CODE))

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def normalized(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def main():
    name=NAMES[10];package=CODE/name;wrapper=CODE/('run_'+name+'_3090.sh')
    c=importlib.import_module(name+'.contract');snapshot=json.loads((DELIVERY/'l10_constprep_before.json').read_text(encoding='utf-8'))
    old=dict(__file__=str(package/'contract.py'),__name__=name+'.old_contract',__package__=name)
    exec(snapshot['original_contract'],old)
    g=c.geometry(272824);checks={}
    assert (c.SCHEMA,c.CORE_START,c.CORE_STOP,c.LOGICAL_LAYERS,c.EPOCHS,c.PREPARE_STEPS)==(520,9,28,51,2,214)
    assert c.ROUTE==old['ROUTE'] and c.DEFAULT_CHECKPOINT==old['DEFAULT_CHECKPOINT'] and g==old['geometry'](272824)
    assert c.REPOOL==old['REPOOL'] and c.PEAKS==old['PEAKS'] and c.DECAYS==old['DECAYS']
    changed_keys={k for k in set(c.RECIPE)|set(old['RECIPE']) if c.RECIPE.get(k)!=old['RECIPE'].get(k)}
    assert changed_keys=={'revision','schedule','prepare_lr'},changed_keys
    for i in range(215):assert c.stage_lrs_at(i,g,'prepare')=={role:1e-6 for role in c.PEAKS}
    for role in c.PEAKS:
        for i in range(4265):assert c.lr_at(i,g,role)==c.stage_lr_at(i,g,role,'formal')==old['lr_at'](i,g,role)
    assert g['warmup_steps']==214 and g['total_steps']==4264
    checks['prepare_all11_groups_constant1e6_formal4264_curve_and_warmup214_unchanged']='PASS'
    allowed={f'code/RSmol/{name}/'+n for n in ('contract.py','optimization.py','checkpoint.py','train.py','smoke.py','README.md')}
    allowed.add(wrapper.relative_to(ROOT).as_posix())
    changed={n for n,h in snapshot['before_files'].items() if normalized(ROOT/n)!=h}
    assert changed==allowed,changed
    for n,h in snapshot['protected_files'].items():assert normalized(ROOT/n)==h,('L5/shared test changed',n)
    for n,h in snapshot['before_files'].items():
        if n not in allowed:assert normalized(ROOT/n)==h,n
    for n in ('train.py','checkpoint.py','smoke.py'):
        s=(package/n).read_text(encoding='utf-8')
        assert 'stage_lrs_at' in s or 'training_stage=training_stage' in s
    assert 'training_stage=stage' in (package/'train.py').read_text(encoding='utf-8')
    checks['L10_only_expected_edits_L5_architecture_data_init_and_reset_unchanged']='PASS'
    report=json.loads((ROOT/'audit_reports/samsone356m_l10_constprep_validation.json').read_text(encoding='utf-8'))['latest']
    assert report['status']=='PASS_LOCAL_CPU' and report['tests']==12 and not report['skipped'] and not report['selected_tests']
    assert report['source_stable_during_tests'] and not report['protected_changed'] and report['code_identity']==c.code_identity()
    for n,h in report['source_raw_sha256'].items():assert sha(ROOT/n)==h,('changed after validation',n)
    checks['full_cpu_gloo_six_resume_points_stage_LR_logs_and_probe_evidence_current']='PASS'
    paths=[*package.rglob('*'),wrapper,*ROOT.glob('tests/*samsone356m_l10_constprep*.py')]
    paths += [DELIVERY/n for n in ('l10_constprep.md','l10_constprep_before.json','sync_l10_constprep.txt')]
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash';sources={}
    for p in paths:
        if not p.is_file() or '__pycache__' in p.parts:continue
        sources[p.relative_to(ROOT).as_posix()]=sha(p)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix=='.sh':
            assert b'\r' not in p.read_bytes()
            subprocess.run([bash,'-n',str(p)],check=True)
        if p.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    preview=subprocess.run([bash,str(wrapper),'--check-args','--output-dir','/tmp/constant prep with spaces'],capture_output=True,text=True,check=True).stdout
    for item in ('schema=520','L10-28x2','logical51','constant_all_groups_LR1e-6','formal_warmup214_at_N272824_then_cosine',
        'formal_epochs2','final_step4264','physical_updates4478','no_E3_E4','stage_all_before_training','cpus=64 memory=256G gpus=8 nodes=1','output_root=/tmp/constant prep with spaces'):
        assert item in preview,(item,preview)
    checks['python310_bash_docs_and_actual_submission_preview']='PASS'
    entries=(DELIVERY/'sync_l10_constprep.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries)) and set(sources).issubset(entries)
    assert not any(NAMES[5] in n for n in entries)
    for n in entries:assert (ROOT/n).is_file() or n=='audit_reports/samsone356m_l10_constprep_delivery.json',n
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',capture_output=True,text=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    meta=json.loads((DELIVERY/'l10_constprep_rm.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes();size=meta['before_prepend']['bytes'];length=meta['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==meta['before_prepend']['sha256']
    assert hashlib.sha256(raw[-size-length:-size]).hexdigest()==meta['entry_sha256']
    subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,check=True)
    checks['L10_sync_inventory_and_previous_RM_bytes_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,changed_files=sorted(changed),protected_files=report['protected_files'],sync_paths=len(entries),preview=preview,
        validation={k:report[k] for k in ('status','tests','skipped','seconds','code_identity')},source_raw_sha256=sources,
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_l10_constprep_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths','validation')}),flush=True)

if __name__=='__main__':main()
