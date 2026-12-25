"""Stdlib audit: three identities, stable local evidence, preserved parents."""
import ast
import hashlib
import importlib
import json
import re
import sys
from build_samsone356m_mesh_t123 import ROOT,CODE,NAMES,DELIVERY,BASELINE,OPS,V2B


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    # T1/T2 remain the released-init experiments. T3 was intentionally revised
    # in place; validate its CURRENT evidence withT4 instead of claiming the
    # old V2B receipt matches the new architecture/source.
    sys.path.insert(0,str(CODE))
    current=importlib.import_module(NAMES[3]+'.contract')
    if current.RECIPE.get('revision')=='v2a_init504_step214_two_epochs_v2':
        from check_samsone356m_v2a_504_training_delivery import main as current_audit
        return current_audit()
    sys.path.insert(0,str(CODE));reports={};modules={}
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[n for n,h in protected.items() if hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=h]
    assert not changed,changed
    for t,name in NAMES.items():
        c=importlib.import_module(name+'.contract');modules[t]=c
        path=ROOT/f'audit_reports/samsone356m_mesh_t{t}_validation.json';r=json.loads(path.read_text(encoding='utf-8'))['latest']
        assert r['status']=='PASS_LOCAL_CPU' and not r['selected_tests'] and not r['skipped']
        assert r['source_stable_during_tests'] and not r['protected_changed'] and r['code_identity']==c.code_identity()
        for n,h in r['source_raw_sha256'].items():assert sha(ROOT/n)==h,('changed after validation',n)
        assert c.EXPERIMENT==t and c.SCHEMA==508+t and c.TEXT_EPOCHS==(1,2)
        assert c.DEFAULT_CHECKPOINT.endswith('/models/Samsone/samsone_356m_model_bf16.ckpt')
        assert c.DEFAULT_DATA.endswith('/data/Mizar/s2_samsone_paths_filtered_v2')
        assert c.RECIPE['added_parameters']=={1:28830,2:2064030,3:3824107}[t]
        assert c.RECIPE['audio_last1']==(t==1) and bool(c.RECIPE['lora'])==(t!=1)
        assert len(c.PEAKS)=={1:9,2:8,3:12}[t]
        g=c.geometry(272824);assert (g['epochs'],g['total_steps'],g['warmup_steps'])==(2,4264,214)
        assert g['checkpoint_steps']==[214,1000,2000,2132,3000,4000,4264]
        assert 'phase_steps' not in g and c.cursor(4264,g)==(2,0)
        assert 'start_phase2' not in (c.PACKAGE/'train.py').read_text(encoding='utf-8')
        for filename in ('checkpoint.py','smoke.py'):
            own=(c.PACKAGE/filename).read_text(encoding='utf-8')
            parent=(CODE/OPS/filename).read_text(encoding='utf-8').replace('E3/E4','E1/E2')
            assert own==parent,filename
        if t==3:
            for filename in ('repool.py','frontend.py','query_spans.py','option_spans.py'):
                assert (c.PACKAGE/filename).read_bytes()==(CODE/V2B/filename).read_bytes(),filename
        else:
            assert not (c.PACKAGE/'repool.py').exists()
        assert not (c.PACKAGE/'source_contract_495.json').exists()
        occupied=[p.parent.name for p in CODE.glob('*/contract.py') if re.search(r'^SCHEMA\s*=\s*'+str(c.SCHEMA)+r'\b',p.read_text(encoding='utf-8'),re.M)]
        assert occupied==[name],occupied
        reports[str(t)]=dict(status=r['status'],tests=r['tests'],seconds=r['seconds'],schema=c.SCHEMA,route=c.ROUTE,code_identity=c.code_identity(),validation_sha256=sha(path))
    assert len({c.ROUTE for c in modules.values()})==3
    assert (modules[2].PACKAGE/'lora.py').read_bytes()==(modules[3].PACKAGE/'lora.py').read_bytes()
    assert modules[2].LORA==modules[3].LORA
    assert len({c.PUBLISHED_SHA256 for c in modules.values()})==1
    old=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'));raw=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(raw[-old['bytes']:]).hexdigest()==old['sha256']
    own=[]
    for c in modules.values():
        own.extend(p for p in c.PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        own.append(CODE/('run_'+c.PACKAGE.name+'_3090.sh'))
    own.extend(p for p in DELIVERY.glob('*') if p.is_file())
    own.extend(ROOT.glob('tests/*samsone356m_mesh_t123*.py'))
    own.extend(ROOT/f'audit_reports/samsone356m_mesh_t{t}_validation.json' for t in NAMES)
    target=ROOT/'audit_reports/samsone356m_mesh_t123_delivery.json'
    own.extend((target,ROOT/'RM.md',DELIVERY/'sync_files.txt'))
    entries=sorted(set(protected)|{p.relative_to(ROOT).as_posix() for p in own})
    (DELIVERY/'sync_files.txt').write_text('\n'.join(entries)+'\n',encoding='utf-8',newline='\n')
    for p in ROOT.glob('tests/*samsone356m_mesh_t123*.py'):ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
    result=dict(status='PASS_LOCAL_DELIVERY',experiments=reports,protected_files=len(protected),protected_changed=changed,
        sync_paths=len(entries),rm_history_preserved=True,production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status=result['status'],tests={t:r['tests'] for t,r in reports.items()},protected_files=len(protected),sync_paths=len(entries))))


if __name__=='__main__':main()
