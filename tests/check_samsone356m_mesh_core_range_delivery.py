"""Standard-library checks of three isolated training deliveries; no remote I/O."""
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
CODE=ROOT/'code/RSmol'
DELIVERY=CODE/'samsone356m_mesh_core_range_ablation'
RANGES={'l10_24':(10,24,481),'l10_28':(10,28,482),'l14_24':(14,24,483)}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sys.path.insert(0,str(CODE))
    contracts={key:importlib.import_module('samsone356m_mesh_'+key+'x2_stage2_from_released.contract') for key in RANGES}
    parent=importlib.import_module('samsone356m_mesh_l14_28x2_stage2_from_released.contract')
    checks={};all_contracts=[*contracts.values(),parent]
    assert len({c.ROUTE for c in all_contracts})==len({c.STAGE for c in all_contracts})==4
    schemas={v[2]:[] for v in RANGES.values()}
    for p in CODE.glob('*/contract.py'):
        found=re.search(r'^SCHEMA\s*=\s*(\d+)',p.read_text(encoding='utf-8'),re.M)
        if found and int(found[1]) in schemas:schemas[int(found[1])].append(p.parent.name)
    for key,c in contracts.items():
        start,end,schema=RANGES[key]
        assert schemas[schema]==[c.PACKAGE.name],schemas
        assert c.SCHEMA==schema and c.STAGE=='MESH_'+key.upper()+'_DIRECT_S2'
        expected=tuple(range(start-1))+tuple(range(start-1,end))*2+tuple(range(end,32))
        assert c.TRACE==expected and c.LOGICAL_LAYERS==32+end-start+1
        assert (c.CORE_START,c.CORE_STOP)==(start-1,end)
        assert c.RECIPE['core_indices']==list(range(start-1,end))
        assert (c.RECIPE['core_start_layer'],c.RECIPE['core_end_layer'])==(start,end)
        assert c.RECIPE['memory_slots']==5 and c.RECIPE['router_count']==6 and c.RECIPE['added_parameters']==28830
    checks['unique_schema_route_stage_and_exact_ranges']='PASS'
    ignore={'route','logical_layers','layer_trace','core_indices','core_start_layer','core_end_layer'}
    common={n:v for n,v in parent.RECIPE.items() if n not in ignore}
    for c in contracts.values():
        assert {n:v for n,v in c.RECIPE.items() if n not in ignore}==common
        assert c.DEFAULT_CHECKPOINT==parent.DEFAULT_CHECKPOINT and c.DEFAULT_DATA==parent.DEFAULT_DATA
        assert c.PUBLISHED_SHA256==parent.PUBLISHED_SHA256
        assert c.PEAKS==parent.PEAKS and c.DECAYS==parent.DECAYS and c.ROUTER_INIT_BIAS==parent.ROUTER_INIT_BIAS
        assert c.geometry(272824)==parent.geometry(272824)
        for i in range(4265):assert c.lrs_at(i,c.geometry(272824))==parent.lrs_at(i,parent.geometry(272824))
    checks['identical_published_s2_data_geometry_recipe_and_all_lr_positions']='PASS'
    allowed={'contract.py','recurrent.py','model.py','preflight.py','staging.py','run.sh','smoke.py'}
    for key,c in contracts.items():
        for source in parent.PACKAGE.rglob('*'):
            rel=source.relative_to(parent.PACKAGE)
            if not source.is_file() or '__pycache__' in rel.parts or source.name in ('README.md','PLAN.md','parent_sources.json','sync_files.txt'):continue
            actual=c.PACKAGE/rel
            assert actual.is_file(),actual
            if rel.as_posix() not in allowed:assert actual.read_bytes()==source.read_bytes(),(key,str(rel))
        before=(parent.PACKAGE/'smoke.py').read_text(encoding='utf-8')
        assert (c.PACKAGE/'smoke.py').read_text(encoding='utf-8')==before.replace('longest full retained v4 sequence','longest full sealed S2 sequence')
        for p in c.PACKAGE.glob('*.py'):
            text=p.read_text(encoding='utf-8');ast.parse(text,feature_version=(3,10))
            for other,other_c in contracts.items():
                if other!=key:assert other_c.PACKAGE.name not in text,(key,p)
            assert 'final_read_output' not in text,(key,p)
    checks['isolated_modules_all_unmodified_algorithms_and_assets_match_original']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    previews={};new_sources={}
    extras=[*DELIVERY.glob('*'),*ROOT.glob('tests/*samsone356m_mesh_core_range*.py')]
    for c in contracts.values():extras.extend([*c.PACKAGE.rglob('*'),CODE/('run_'+c.PACKAGE.name+'_3090.sh')])
    for p in extras:
        if not p.is_file() or '__pycache__' in p.parts:continue
        new_sources[p.relative_to(ROOT).as_posix()]=sha(p)
        if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
        if p.suffix=='.sh':
            assert b'\r' not in p.read_bytes(),p
            subprocess.run([bash,'-n',str(p)],check=True)
        if p.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',p.read_text(encoding='utf-8'),re.S):
                subprocess.run([bash,'-n'],input=block,text=True,check=True)
    for key,c in contracts.items():
        script=CODE/('run_'+c.PACKAGE.name+'_3090.sh')
        preview=subprocess.run([bash,str(script),'--check-args','--output-dir','/tmp/'+key+' with spaces'],text=True,capture_output=True,check=True)
        text=preview.stdout;previews[key]=text
        for expected in (f'schema={c.SCHEMA} stage={c.STAGE} core=L{RANGES[key][0]}-{RANGES[key][1]} loops2',
            f'physical32 logical{c.LOGICAL_LAYERS} slots5 routers6 params28830',
            'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1',
            'projector3e-5 LM5e-5 routers1e-4','output_root=/tmp/'+key+' with spaces',
            'released_init fresh_original_routers skip_project_stage1'):
            assert expected in text,(key,expected,text)
        text=script.read_text(encoding='utf-8')
        assert 'log/'+c.PACKAGE.name in text and c.ROUTE+'/index_cache' in text
        assert 's356-'+key+'-s2-' in text
        prefix='samsone356m_mesh_core_'+key+'_s2_'
        for name in ('staging.py','run.sh'):assert prefix in (c.PACKAGE/name).read_text(encoding='utf-8')
    checks['python310_ast_bash_readmes_actual_previews_and_private_paths']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,value in protected.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    assert not changed,changed
    checks['existing_426_sources_unchanged']='PASS'
    validation={}
    for key,c in contracts.items():
        report=json.loads((ROOT/'audit_reports'/('samsone356m_mesh_core_range_'+key+'_validation.json')).read_text(encoding='utf-8'))['latest']
        assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests'],key
        assert report['source_stable_during_tests'] and not report['protected_changed']
        for name,value in report['source_raw_sha256'].items():assert sha(ROOT/name)==value,('changed after validation',name)
        assert report['code_identity']==c.code_identity()
        validation[key]={n:report[n] for n in ('status','schema','stage','tests','skipped','seconds','code_identity')}
    cross=json.loads((ROOT/'audit_reports/samsone356m_mesh_core_range_cross_validation.json').read_text(encoding='utf-8'))
    assert cross['status']=='PASS_LOCAL_CROSS' and not cross['skipped'] and cross['source_stable_during_tests']
    for name,value in cross['source_raw_sha256'].items():assert sha(ROOT/name)==value,('changed after cross validation',name)
    assert cross['code_identities']=={**{k:c.code_identity() for k,c in contracts.items()},'l14_28':parent.code_identity()}
    checks['three_full_cpu_suites_and_cross_resume_current_source_evidence']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries))
    missing=[p for p in entries if not (ROOT/p).is_file() and p!='audit_reports/samsone356m_mesh_core_range_delivery.json']
    assert not missing,missing
    assert set(new_sources).issubset(entries),set(new_sources)-set(entries)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    for name in new_sources:
        if Path(name).suffix in ('.py','.sh'):assert (ROOT/name).read_bytes().endswith(b'\n'),name
    checks['complete_sync_inventory_and_not_ignored']='PASS'
    rm=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'))
    raw=(ROOT/'RM.md').read_bytes();before=rm['before_prepend'];size=before['bytes'];entry_size=rm['entry_bytes']
    assert hashlib.sha256(raw[-size:]).hexdigest()==before['sha256'],'old RM bytes changed'
    assert hashlib.sha256(raw[-size-entry_size:-size]).hexdigest()==rm['entry_sha256'],'new RM entry changed'
    diff=subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,text=True,capture_output=True)
    assert diff.returncode==0,(diff.stdout,diff.stderr)
    checks['rm_prepend_preserved_existing_history']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation=validation,
        cross_validation={k:cross[k] for k in ('status','tests','skipped','seconds')},
        protected_files=len(protected),protected_changed=changed,sync_paths=len(entries),previews=previews,
        new_source_raw_sha256=new_sources,rm_history_bytes_preserved=True,
        production_checkpoint='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_mesh_core_range_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}),flush=True)


if __name__=='__main__':main()
