"""Current T3/T4 receipt; old T123 evidence remains historical, T1/T2 unchanged."""
import ast
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
from revise_samsone356m_mesh_t34_v2a import ROOT,CODE,NAMES,DELIVERY,V2A,SOURCE,T3,T4


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    sys.path.insert(0,str(CODE));reports={};modules={}
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    before=json.loads((DELIVERY/'before.json').read_text(encoding='utf-8'))
    source=importlib.import_module(SOURCE+'.contract');source_capsule=json.loads((DELIVERY/'source_contract_504_step214.json').read_text(encoding='utf-8'))
    assert source_capsule['code']==source.code_identity() and source_capsule['recipe']==source.RECIPE
    old_reports={t:json.loads((ROOT/f'audit_reports/samsone356m_mesh_t{t}_validation.json').read_text(encoding='utf-8'))['latest'] for t in (1,2)}
    for t,r in old_reports.items():
        name=f'samsone356m_mesh_l14_28x2_t{t}_'+('whisper_last1' if t==1 else 'loop2_lora_r8')
        assert r['status']=='PASS_LOCAL_CPU' and importlib.import_module(name+'.contract').code_identity()==r['code_identity']
    for t,name in NAMES.items():
        c=importlib.import_module(name+'.contract');modules[t]=c
        path=ROOT/f'audit_reports/samsone356m_mesh_t{t}_v2a_init504_validation.json';r=json.loads(path.read_text(encoding='utf-8'))['latest']
        assert r['status']=='PASS_LOCAL_CPU' and r['tests']==19 and not r['selected_tests'] and not r['skipped']
        assert r['source_stable_during_tests'] and not r['protected_changed'] and r['code_identity']==c.code_identity()
        for n,h in r['source_raw_sha256'].items():assert sha(ROOT/n)==h,('changed after validation',n)
        assert c.EXPERIMENT==t and c.SCHEMA==508+t and c.TEXT_EPOCHS==(1,2)
        assert c.DEFAULT_CHECKPOINT.endswith('/formal_20261224_114039111643400/formal/checkpoints/model--step-214.ckpt')
        assert c.SOURCE_CONTRACT==source_capsule and c.RECIPE['source_model_step']==214
        assert c.RECIPE['source_model_contract_sha256']==c.digest(source_capsule)
        assert c.RECIPE['revision']=='v2a_init504_step214_two_epochs_v2'
        assert c.REPOOL['parameters']==1465165 and 'value_head_dim' not in c.REPOOL
        assert c.RECIPE['added_parameters']=={3:3529195,4:1493995}[t]
        assert c.RECIPE['audio_last1']==(t==4) and bool(c.LORA)==(t==3)
        assert len(c.PEAKS)=={3:12,4:13}[t]
        assert (c.PACKAGE/'repool.py').read_bytes()==(CODE/V2A/'repool.py').read_bytes()
        assert (c.PACKAGE/'source_contract_504_step214.json').read_bytes()==(DELIVERY/'source_contract_504_step214.json').read_bytes()
        g=c.geometry(272824);assert (g['total_steps'],g['warmup_steps'])==(4264,214)
        assert g['checkpoint_steps']==[214,1000,2000,2132,3000,4000,4264] and c.cursor(4264,g)==(2,0)
        assert 'phase_steps' not in g and 'start_phase2' not in (c.PACKAGE/'train.py').read_text(encoding='utf-8')
        if t==3:
            assert c.ROUTE!=before['old_t3_route'] and c.RECIPE!=before['old_t3_recipe']
            assert (c.PACKAGE/'lora.py').read_bytes()==(CODE/'samsone356m_mesh_l14_28x2_t2_loop2_lora_r8/lora.py').read_bytes()
        else:
            assert not (c.PACKAGE/'lora.py').exists()
            assert 'trainable block3' in c.REPOOL['keys_values']
        # Keep source/schema collision checks explicit even with T3's same511.
        occupied=[p.parent.name for p in CODE.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*'+str(c.SCHEMA)+r'\b',p.read_text(encoding='utf-8'),re.M)]
        assert occupied==[name],occupied
        reports[str(t)]=dict(status=r['status'],tests=r['tests'],seconds=r['seconds'],schema=c.SCHEMA,route=c.ROUTE,
            code_identity=c.code_identity(),validation_sha256=sha(path))
    assert modules[3].ROUTE!=modules[4].ROUTE
    assert (modules[3].PACKAGE/'initialization.py').read_bytes()==(modules[4].PACKAGE/'initialization.py').read_bytes()
    for filename in ('data.py','epoch_views.py','checkpoint.py','smoke.py','optimization.py','train.py'):
        assert (modules[3].PACKAGE/filename).read_bytes()==(modules[4].PACKAGE/filename).read_bytes(),filename
    old=before['rm'];raw=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(raw[-old['bytes']:]).hexdigest()==old['sha256']
    own=[]
    for c in modules.values():
        own.extend(p for p in c.PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        own.append(CODE/('run_'+c.PACKAGE.name+'_3090.sh'))
    own.extend(p for p in DELIVERY.glob('*') if p.is_file())
    own.extend(ROOT.glob('tests/*samsone356m_mesh_t34*.py'))
    own.extend((ROOT/'tests/check_samsone356m_v2a_504_training_delivery.py',ROOT/'tests/check_samsone356m_mesh_t123_delivery.py',
        CODE/'samsone356m_mesh_t123_delivery/README.md'))
    own.extend(ROOT/f'audit_reports/samsone356m_mesh_t{t}_v2a_init504_validation.json' for t in NAMES)
    target=ROOT/'audit_reports/samsone356m_mesh_t34_v2a_init504_delivery.json'
    own.extend((target,ROOT/'RM.md',DELIVERY/'sync_files.txt'))
    entries=sorted(set(protected)|{p.relative_to(ROOT).as_posix() for p in own})
    (DELIVERY/'sync_files.txt').write_text('\n'.join(entries)+'\n',encoding='utf-8',newline='\n')
    for c in modules.values():
        for p in c.PACKAGE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    result=dict(status='PASS_LOCAL_DELIVERY',experiments=reports,unchanged_T1_T2={str(t):r['code_identity'] for t,r in old_reports.items()},
        old_T3_preserved_in_snapshot=True,protected_files=len(protected),protected_changed=changed,sync_paths=len(entries),
        rm_history_preserved=True,source_model_schema=504,source_model_step=214,source_code=source_capsule['code'],
        production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    assert all((ROOT/n).is_file() for n in entries),'missing synchronization input'
    assert all(Path(n).suffix in ('.py','.json','.sh','.md','.txt') for n in entries),'unexpected weight/audio artifact'
    print(json.dumps(dict(status=result['status'],tests={t:r['tests'] for t,r in reports.items()},protected_files=len(protected),sync_paths=len(entries))))


if __name__=='__main__':main()
