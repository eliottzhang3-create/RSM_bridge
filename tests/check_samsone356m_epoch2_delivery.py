"""Standard-library final checks; no weights, audio, ML imports or submissions."""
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
sys.path[:0]=[str(ROOT/'code/RSmol'),str(ROOT/'tests')]
from build_samsone356m_epoch2_ablation import VARIANTS,DELIVERY,permutation_data,permutation_train


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    contracts={key:importlib.import_module(cfg['package']+'.contract') for key,cfg in VARIANTS.items()}
    checks={};schema_map={cfg['schema']:[] for cfg in VARIANTS.values()}
    for p in (ROOT/'code/RSmol').glob('*/contract.py'):
        found=re.search(r'^SCHEMA\s*=\s*(\d+)',p.read_text(encoding='utf-8'),re.M)
        if found and int(found[1]) in schema_map:schema_map[int(found[1])].append(p.parent.name)
    assert len({c.ROUTE for c in contracts.values()})==len({c.STAGE for c in contracts.values()})==4
    for key,cfg in VARIANTS.items():
        c=contracts[key];parent=importlib.import_module(cfg['parent']+'.contract')
        assert schema_map[cfg['schema']]==[cfg['package']],schema_map
        assert c.SCHEMA==cfg['schema'] and c.STAGE==key.upper()+'_DIRECT_S2'
        assert c.SEED==cfg['seed']==c.RECIPE['seed'] and c.RECIPE['experiment_id']==key.upper()
        assert c.DEFAULT_DATA==parent.DEFAULT_DATA and c.DEFAULT_CHECKPOINT==parent.DEFAULT_CHECKPOINT
        assert c.DEFAULT_DATA.endswith('s2_samsone_paths_filtered_v2')
        assert c.PUBLISHED_SHA256==parent.PUBLISHED_SHA256
        assert c.TRACE==parent.TRACE and len(c.TRACE)==(43 if cfg['mesh'] else 32)
        assert c.PEAKS==parent.PEAKS and c.DECAYS==parent.DECAYS
        ignore={'route','seed','experiment_id','text_view_policy'}
        assert {n:v for n,v in c.RECIPE.items() if n not in ignore}=={n:v for n,v in parent.RECIPE.items() if n not in ignore}
        for i in range(4265):assert c.lrs_at(i,c.geometry(272824))==parent.lrs_at(i,parent.geometry(272824))
        for name in ('model.py','initialization.py','optimization.py','checkpoint.py','native_text.py','native_preprocessing.py'):
            assert (c.PACKAGE/name).read_bytes()==(parent.PACKAGE/name).read_bytes(),(key,name)
        if cfg['mesh']:assert (c.PACKAGE/'recurrent.py').read_bytes()==(parent.PACKAGE/'recurrent.py').read_bytes()
        else:assert not (c.PACKAGE/'recurrent.py').exists()
        for p in (parent.PACKAGE/'assets').rglob('*'):
            if p.is_file():assert p.read_bytes()==(c.PACKAGE/p.relative_to(parent.PACKAGE)).read_bytes(),p
        if cfg['permute']:
            assert (c.PACKAGE/'epoch_views.py').read_bytes()==(ROOT/'tests/samsone356m_epoch2_view_template.py').read_bytes()
            assert (c.PACKAGE/'data.py').read_text(encoding='utf-8')==permutation_data((parent.PACKAGE/'data.py').read_text(encoding='utf-8'))
            assert (c.PACKAGE/'train.py').read_text(encoding='utf-8')==permutation_train((parent.PACKAGE/'train.py').read_text(encoding='utf-8'))
            assert 'longest_epoch' in (c.PACKAGE/'smoke.py').read_text(encoding='utf-8')
        else:
            for name in ('data.py','train.py','smoke.py'):assert (c.PACKAGE/name).read_bytes()==(parent.PACKAGE/name).read_bytes()
            assert not (c.PACKAGE/'epoch_views.py').exists()
        for p in c.PACKAGE.glob('*.py'):
            text=p.read_text(encoding='utf-8')
            for other,other_cfg in VARIANTS.items():
                if other!=key:assert other_cfg['package'] not in text,(key,p)
    assert contracts['t1'].RECIPE['text_view_policy']==contracts['t2'].RECIPE['text_view_policy']
    assert contracts['t3'].RECIPE['text_view_policy']==contracts['t4'].RECIPE['text_view_policy']=={'epoch1':'original','epoch2':'original'}
    checks['four_distinct_contracts_correct_architecture_seeds_policy_and_all_lr']='PASS'
    checks['unchanged_parent_core_assets_and_exact_epoch_view_changes']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    sources=[*DELIVERY.glob('*'),*ROOT.glob('tests/*samsone356m_epoch2*.py')]
    for c in contracts.values():sources.extend([*c.PACKAGE.rglob('*'),c.PACKAGE.parent/('run_'+c.PACKAGE.name+'_3090.sh')])
    new_sources={}
    for p in sources:
        if not p.is_file() or '__pycache__' in p.parts:continue
        new_sources[p.relative_to(ROOT).as_posix()]=sha(p)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix in ('.py','.sh'):assert p.read_bytes().endswith(b'\n'),p
        if p.suffix=='.sh':
            assert b'\r' not in p.read_bytes(),p
            subprocess.run([bash,'-n',str(p)],check=True)
        if p.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    previews={}
    for key,c in contracts.items():
        cfg=VARIANTS[key];wrapper=c.PACKAGE.parent/('run_'+c.PACKAGE.name+'_3090.sh')
        text=subprocess.run([bash,str(wrapper),'--check-args','--output-dir','/tmp/'+key+' with spaces'],text=True,capture_output=True,check=True).stdout
        previews[key]=text
        expected_order='original,uniform24' if cfg['permute'] else 'original,original'
        for expected in (f"experiment={key.upper()} schema={cfg['schema']} seed={cfg['seed']} text_epochs={expected_order}",
            'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1',
            'output_root=/tmp/'+key+' with spaces','physical32 logical'+str(len(c.TRACE)),
            'projector3e-5 LM5e-5','samsone_356m_model_bf16.ckpt','s2_samsone_paths_filtered_v2'):
            assert expected in text,(key,expected,text)
        source=wrapper.read_text(encoding='utf-8')
        assert c.ROUTE+'/index_cache' in source and 'log/'+c.PACKAGE.name in source and 's356-'+key+'-s2-' in source
        prefix='samsone356m_'+key+'_s2_'
        for name in ('run.sh','staging.py'):assert prefix in (c.PACKAGE/name).read_text(encoding='utf-8')
    checks['python310_ast_bash_readmes_real_previews_private_paths']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[p for p,value in protected.items() if hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    assert not changed,changed
    checks['original_520_sources_unchanged']='PASS'
    validation={}
    for key,c in contracts.items():
        report=json.loads((ROOT/f'audit_reports/samsone356m_epoch2_{key}_validation.json').read_text(encoding='utf-8'))['latest']
        assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests'],key
        assert report['source_stable_during_tests'] and not report['protected_changed']
        for p,value in report['source_raw_sha256'].items():assert sha(ROOT/p)==value,('changed since tests',p)
        assert report['code_identity']==c.code_identity()
        validation[key]={n:report[n] for n in ('status','schema','stage','tests','skipped','seconds','code_identity')}
    cross=json.loads((ROOT/'audit_reports/samsone356m_epoch2_cross_validation.json').read_text(encoding='utf-8'))
    assert cross['status']=='PASS_LOCAL_CROSS' and not cross['skipped'] and cross['source_stable_during_tests']
    for p,value in cross['source_raw_sha256'].items():assert sha(ROOT/p)==value,('changed since cross tests',p)
    assert cross['code_identities']=={key:c.code_identity() for key,c in contracts.items()}
    checks['four_full_cpu_suites_and_cross_checks_match_current_sources']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries))
    missing=[p for p in entries if not (ROOT/p).is_file() and p!='audit_reports/samsone356m_epoch2_delivery.json']
    assert not missing,missing
    assert set(new_sources).issubset(entries),set(new_sources)-set(entries)
    assert set(protected).issubset(entries),set(protected)-set(entries)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['sync_inventory_exists_and_not_ignored']='PASS'
    rm=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'))
    before=rm['before_prepend'];raw=(ROOT/'RM.md').read_bytes();size=before['bytes'];entry_size=rm['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==before['sha256'],'old RM bytes changed'
    assert hashlib.sha256(raw[-size-entry_size:-size]).hexdigest()==rm['entry_sha256'],'new RM entry changed'
    diff=subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,text=True,capture_output=True)
    assert diff.returncode==0,(diff.stdout,diff.stderr)
    checks['rm_history_bytes_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation=validation,
        cross_validation={n:cross[n] for n in ('status','tests','skipped','seconds')},protected_files=len(protected),protected_changed=changed,
        sync_paths=len(entries),preview=previews,new_source_raw_sha256=new_sources,rm_history_bytes_preserved=True,
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_epoch2_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({n:result[n] for n in ('status','checks','protected_files','sync_paths')}),flush=True)


if __name__=='__main__':main()
