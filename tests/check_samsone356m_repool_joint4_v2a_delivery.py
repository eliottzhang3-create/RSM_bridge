"""Stdlib delivery audit: in-place V2-A source214 restart and unchanged architecture."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from build_samsone356m_repool_joint4_v2a import ROOT,CODE,PACKAGE,DELIVERY,WRAPPER,NAME,PARENT,PREFIX


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    sys.path.insert(0,str(CODE));c=importlib.import_module(NAME+'.contract')
    p=CODE/PARENT;report=json.loads((ROOT/'audit_reports/samsone356m_repool_joint4_v2a_validation.json').read_text(encoding='utf-8'))['latest']
    assert report['status']=='PASS_LOCAL_CPU' and report['skipped']==0 and not report['selected_tests']
    assert report['source_stable_during_tests'] and not report['protected_changed'] and report['code_identity']==c.code_identity()
    for n,h in report['source_raw_sha256'].items():assert sha(ROOT/n)==h,('changed after validation',n)
    protected=json.loads((DELIVERY/'init214_parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    identical=['recurrent.py','frontend.py','query_spans.py','option_spans.py','native_text.py','native_preprocessing.py','native_template.json','upstream_assets.json',
        'data.py','epoch_views.py','train.py','checkpoint.py','smoke.py']
    for n in identical:assert (PACKAGE/n).read_bytes()==(p/n).read_bytes(),n
    assert (PACKAGE/'staging.py').read_text(encoding='utf-8')==(p/'staging.py').read_text(encoding='utf-8').replace('samsone356m_repool_qo_joint4_',PREFIX)
    assert not (PACKAGE/'source_contract_495.json').exists()
    assert c.DEFAULT_CHECKPOINT.endswith('/formal_20261224_142747646616607/formal/checkpoints/model--step-214.ckpt')
    assert c.RECIPE['revision']=='init214_model_only_restart_v2' and c.RECIPE['source_model_step']==214
    assert c.SOURCE_CONTRACT['schema']==505 and c.SOURCE_CONTRACT['step']==214
    assert c.SOURCE_CONTRACT['route']!=c.ROUTE
    assert c.SOURCE_CONTRACT['code']==json.loads((DELIVERY/'init214_before.json').read_text(encoding='utf-8'))['old_source_code']
    assert c.RECIPE['source_model_contract_sha256']==c.digest(c.SOURCE_CONTRACT)
    assert c.SCHEMA==505 and c.TEXT_EPOCHS==(1,2,3,4) and c.RECIPE['lora'] is False
    assert c.PHASE1_PEAKS['repool_projector_decay']==c.PHASE1_PEAKS['repool_projector_no_decay']==6e-5
    parent=importlib.import_module(PARENT+'.contract')
    assert c.PHASE_PEAKS==parent.PHASE_PEAKS and c.DECAYS==parent.DECAYS
    assert c.REPOOL['v2a_parameters']==12 and c.REPOOL['parameters']==1465165 and c.RECIPE['added_parameters']==1493995
    assert len(c.PEAKS)==11
    g=c.geometry(272824);assert (g['phase_steps'],g['total_steps'],g['warmup_steps'])==(4264,8528,214)
    assert c.phase_state(4264,g)==dict(phase_id=2,phase_step=0)
    for role in c.PEAKS:assert c.lr_at(4264,g,role)==1e-6
    assert json.loads(json.dumps(c.RECIPE))==c.RECIPE
    occupied=[x.parent.name for x in CODE.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*505\b',x.read_text(encoding='utf-8'),re.M)]
    assert occupied==[NAME],occupied
    for x in PACKAGE.glob('*.py'):ast.parse(x.read_text(encoding='utf-8'),feature_version=(3,10))
    old=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(raw[-old['bytes']:]).hexdigest()==old['sha256']
    old=json.loads((DELIVERY/'init214_before.json').read_text(encoding='utf-8'))['rm']
    assert hashlib.sha256(raw[-old['bytes']:]).hexdigest()==old['sha256']
    target=ROOT/'audit_reports/samsone356m_repool_joint4_v2a_delivery.json'
    evidence=ROOT/'audit_reports/samsone356m_repool_joint4_v2a_validation.json'
    own=[x for x in PACKAGE.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
    own+=[x for x in DELIVERY.glob('*') if x.is_file()]
    own+=list(ROOT.glob('tests/*samsone356m_repool_joint4_v2a*.py'))
    own+=[WRAPPER,evidence,target,ROOT/'RM.md',DELIVERY/'sync_files.txt']
    # Keep existing runtime/CPU validation dependencies reviewable in the same sync list.
    entries=sorted(set(protected)|{x.relative_to(ROOT).as_posix() for x in own})
    (DELIVERY/'sync_files.txt').write_text('\n'.join(entries)+'\n',encoding='utf-8',newline='\n')
    result=dict(status='PASS_LOCAL_DELIVERY',schema=c.SCHEMA,route=c.ROUTE,tests=report['tests'],skipped=report['skipped'],seconds=report['seconds'],
        code_identity=c.code_identity(),protected_files=len(protected),protected_changed=changed,unchanged504_files=identical,
        sync_paths=len(entries),validation_sha256=sha(evidence),rm_history_preserved=True,
        initialization='source505_step214_model_only_restart_fullE1E4',source_model_step=214,new_training_steps=g['total_steps'],
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','tests','skipped','protected_files','sync_paths')}))


if __name__=='__main__':main()
