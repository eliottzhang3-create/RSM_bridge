"""Final stdlib delivery checks; never reads weights/audio or submits jobs."""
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
from build_samsone356m_mesh_l14_28_epoch2_permute import NAME,PACKAGE,PARENT,DELIVERY,WRAPPER,SCHEMA,STAGE,EXPERIMENT,PREFIX


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    c=importlib.import_module(NAME+'.contract')
    t2=importlib.import_module(PARENT.name+'.contract')
    original=importlib.import_module('samsone356m_mesh_l14_28x2_stage2_from_released.contract')
    checks={}
    assert (c.SCHEMA,c.STAGE,c.RECIPE['experiment_id'])==(SCHEMA,STAGE,EXPERIMENT)
    assert (c.CORE_START,c.CORE_STOP,c.LOGICAL_LAYERS)==(13,28,47)
    assert c.TRACE==original.TRACE==tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32))
    assert c.RECIPE['core_indices']==list(range(13,28))
    assert (c.RECIPE['core_start_layer'],c.RECIPE['core_end_layer'])==(14,28)
    assert (c.RECIPE['physical_layers'],c.RECIPE['logical_layers'],c.RECIPE['loops'],c.RECIPE['memory_slots'],c.RECIPE['router_count'],c.RECIPE['added_parameters'])==(32,47,2,5,6,28830)
    occupied=[]
    for p in PACKAGE.parent.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*'+str(SCHEMA)+r'\b',p.read_text(encoding='utf-8'),re.M):occupied.append(p.parent.name)
    assert occupied==[NAME],occupied
    assert len({c.ROUTE,t2.ROUTE,original.ROUTE})==3
    assert len({c.STAGE,t2.STAGE,original.STAGE})==3
    checks['unique_schema_and_exact_l14_28x2_47_trace']='PASS'
    ignore={'route','experiment_id','logical_layers','layer_trace','core_indices','core_end_layer'}
    assert {k:v for k,v in c.RECIPE.items() if k not in ignore}=={k:v for k,v in t2.RECIPE.items() if k not in ignore}
    for name in ('DEFAULT_DATA','DEFAULT_CHECKPOINT','PUBLISHED_SHA256','SEED','PEAKS','DECAYS','ROUTER_INIT_BIAS'):
        assert getattr(c,name)==getattr(t2,name)==getattr(original,name),name
    assert c.DEFAULT_DATA.endswith('s2_samsone_paths_filtered_v2') and c.SEED==1234
    g=c.geometry(272824);assert g==t2.geometry(272824)==original.geometry(272824)
    for step in range(4265):assert c.lrs_at(step,g)==t2.lrs_at(step,g)==original.lrs_at(step,g)
    allowed={'contract.py','model.py','recurrent.py','preflight.py','staging.py','run.sh','README.md'}
    for path in PARENT.rglob('*'):
        rel=path.relative_to(PARENT)
        if not path.is_file() or '__pycache__' in rel.parts or path.name in ('PLAN.md','parent_sources.json','sync_files.txt'):continue
        assert (PACKAGE/rel).is_file(),rel
        if rel.as_posix() not in allowed:assert path.read_bytes()==(PACKAGE/rel).read_bytes(),rel
    for name in ('model.py','recurrent.py'):
        assert (PACKAGE/name).read_text(encoding='utf-8')==(PARENT/name).read_text(encoding='utf-8').replace('MeSH l14_24 trajectory','MeSH l14_28 trajectory')
    for path in PACKAGE.glob('*.py'):
        text=path.read_text(encoding='utf-8')
        assert PARENT.name not in text and 'samsone356m_t3_' not in text and 'samsone356m_t4_' not in text,path
    checks['same_t2_data_permutations_train_loss_optimizer_lrs_and_assets']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    sources=[*PACKAGE.rglob('*'),WRAPPER,*DELIVERY.glob('*'),*ROOT.glob('tests/*samsone356m_mesh_l14_28_epoch2_permute*.py')]
    new_sources={}
    for path in sources:
        if not path.is_file() or '__pycache__' in path.parts:continue
        new_sources[path.relative_to(ROOT).as_posix()]=sha(path)
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
        if path.suffix in ('.py','.sh'):assert path.read_bytes().endswith(b'\n'),path
        if path.suffix=='.sh':
            assert b'\r' not in path.read_bytes(),path
            subprocess.run([bash,'-n',str(path)],check=True)
        if path.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',path.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    preview=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/l14 28 epoch2'],text=True,capture_output=True,check=True).stdout
    for expected in (f'experiment={EXPERIMENT} schema={SCHEMA} seed=1234 text_epochs=original,uniform24',
        'L14-28x2 physical32 logical47 slots5 routers6 params28830',
        'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1','GBS128 micro4 GA4',
        'projector3e-5 LM5e-5 routers1e-4','output_root=/tmp/l14 28 epoch2',c.DEFAULT_DATA,c.DEFAULT_CHECKPOINT):
        assert expected in preview,(expected,preview)
    wrapper=WRAPPER.read_text(encoding='utf-8')
    assert c.ROUTE+'/index_cache' in wrapper and 'log/'+NAME in wrapper and 's356-l14-28-e2p-' in wrapper
    for name in ('run.sh','staging.py'):assert PREFIX in (PACKAGE/name).read_text(encoding='utf-8')
    checks['python310_ast_bash_readmes_real_preview_and_private_paths']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,value in protected.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    assert not changed,changed
    checks['original_sources_unchanged']='PASS'
    report=json.loads((ROOT/'audit_reports/samsone356m_mesh_l14_28_epoch2_permute_validation.json').read_text(encoding='utf-8'))['latest']
    assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests']
    assert report['source_stable_during_tests'] and not report['protected_changed']
    for name,value in report['source_raw_sha256'].items():assert sha(ROOT/name)==value,('changed after validation',name)
    assert report['code_identity']==c.code_identity()
    checks['full_cpu_suite_bound_to_current_sources']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries))
    missing=[name for name in entries if not (ROOT/name).is_file() and name!='audit_reports/samsone356m_mesh_l14_28_epoch2_permute_delivery.json']
    assert not missing,missing
    assert set(new_sources).issubset(entries),set(new_sources)-set(entries)
    assert set(protected).issubset(entries),set(protected)-set(entries)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['sync_inventory_exists_not_ignored']='PASS'
    metadata=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'))
    before=metadata['before_prepend'];size=before['bytes'];entry_size=metadata['entry_bytes'];raw=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(raw[-size:]).hexdigest()==before['sha256'],'RM history modified'
    assert hashlib.sha256(raw[-size-entry_size:-size]).hexdigest()==metadata['entry_sha256'],'RM entry modified'
    diff=subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,text=True,capture_output=True)
    assert diff.returncode==0,(diff.stdout,diff.stderr)
    checks['rm_history_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation={k:report[k] for k in ('status','tests','skipped','seconds','code_identity')},
        protected_files=len(protected),protected_changed=changed,sync_paths=len(entries),preview=preview,new_source_raw_sha256=new_sources,
        rm_history_bytes_preserved=True,production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_mesh_l14_28_epoch2_permute_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}),flush=True)


if __name__=='__main__':main()
