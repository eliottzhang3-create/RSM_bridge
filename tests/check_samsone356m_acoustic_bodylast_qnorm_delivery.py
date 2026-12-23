"""Stdlib-only delivery checks; no model/audio loading or GPU submissions."""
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
from build_samsone356m_acoustic_bodylast_qnorm import NAME,PACKAGE,PARENT,DELIVERY,WRAPPER,SCHEMA,STAGE,PREFIX


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    c=importlib.import_module(NAME+'.contract');parent=importlib.import_module(PARENT.name+'.contract')
    checks={};occupied=[]
    for path in PACKAGE.parent.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*498\b',path.read_text(encoding='utf-8'),re.M):occupied.append(path.parent.name)
    assert occupied==[NAME],occupied
    assert (c.SCHEMA,c.STAGE,c.RECIPE['experiment_id'])==(SCHEMA,STAGE,'ACOUSTIC_BODYLAST_QNORM')
    assert c.ROUTE!=parent.ROUTE and c.TRACE==parent.TRACE
    assert (c.CORE_START,c.CORE_STOP,c.LOGICAL_LAYERS)==(13,28,47)
    assert (c.RECIPE['memory_slots'],c.RECIPE['router_count'],c.RECIPE['added_parameters'])==(5,6,373854)
    assert c.ACOUSTIC['parameters']==345024 and (c.ACOUSTIC['heads'],c.ACOUSTIC['head_dim'])==(4,32)
    assert c.ACOUSTIC['norm_init']=='ones' and c.ACOUSTIC['output_init']=='zeros' and not c.ACOUSTIC['bias']
    assert c.RECIPE['text_view_policy']==parent.RECIPE['text_view_policy']
    for key in c.RECIPE.keys()-{'acoustic','experiment_id','route','initialization'}:
        assert c.RECIPE[key]==parent.RECIPE[key],key
    for key in c.ACOUSTIC.keys()-{'version','query','injection','empty_body'}:
        assert c.ACOUSTIC[key]==parent.ACOUSTIC[key],key
    assert 'last nonblank BODY token' in c.ACOUSTIC['query']
    assert 'same BODY-last position' in c.ACOUSTIC['injection'] and 'no broadcast' in c.ACOUSTIC['injection']
    assert 'keep row and supervision' in c.ACOUSTIC['empty_body']
    for name in ('DEFAULT_DATA','PUBLISHED_SHA256','SEED','ROUTER_INIT_BIAS'):assert getattr(c,name)==getattr(parent,name),name
    assert c.DEFAULT_CHECKPOINT.endswith('/formal_20261223_015051626117189/formal/checkpoints/model--step-214.ckpt')
    prior=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_reinit214_before.json').read_text(encoding='utf-8'))
    source=json.loads((PACKAGE/'source_contract_498.json').read_text(encoding='utf-8'))
    assert source['recipe']==prior['recipe'] and source['code']==prior['code_identity']
    assert (source['schema_version'],source['total_step'])==(498,214)
    assert source['published_sha256']==c.PUBLISHED_SHA256
    for key in c.RECIPE.keys()-{'initialization'}:assert c.RECIPE[key]==source['recipe'][key],key
    assert 'step214 model only' in c.RECIPE['initialization']
    assert c.DEFAULT_DATA.endswith('s2_samsone_paths_filtered_v2') and c.SEED==1234
    assert len(c.PEAKS)==len(c.DECAYS)==7
    g=c.geometry(272824);assert g==parent.geometry(272824)
    for i in range(4265):
        for role in parent.PEAKS:assert c.lr_at(i,g,role)==parent.lr_at(i,g,role)
    assert c.PEAKS['acoustic_decay']==c.PEAKS['acoustic_no_decay']==2e-4
    assert (c.DECAYS['acoustic_decay'],c.DECAYS['acoustic_no_decay'])==(.01,0.)
    checks['unique_contract_l14_28_r2m5_query_norm_and_seven_lr_groups']='PASS'
    for name in ('acoustic.py','frontend.py','recurrent.py','optimization.py',
            'train.py','checkpoint.py','epoch_views.py','native_text.py','native_preprocessing.py','smoke.py'):
        assert (PACKAGE/name).read_bytes()==(PARENT/name).read_bytes(),name
    for path in (PARENT/'assets').rglob('*'):
        if path.is_file():assert path.read_bytes()==(PACKAGE/path.relative_to(PARENT)).read_bytes(),path
    for path in PACKAGE.glob('*.py'):
        source=path.read_text(encoding='utf-8')
        assert PARENT.name not in source and 'samsone356m_t2_mesh_l14_24_epoch2_permute' not in source,path
    assert 'first Core direct output' in c.ACOUSTIC['query']
    assert 'unmodified original X2' in c.ACOUSTIC['second_router_query']
    spans=(PACKAGE/'option_spans.py').read_text(encoding='utf-8')
    data=(PACKAGE/'data.py').read_text(encoding='utf-8')
    assert 'prompt_only_body_last_nonblank_exact_native_bpe_v1' in spans
    assert "body_metadata(row,dataset,result)" in data and "i in x['body_end_positions']" in data
    assert all(name in data for name in ('body_last_audit','query_tokens_by_epoch','empty_bodies_by_epoch','no_query_rows_by_epoch'))
    checks['isolated_sources_parent_training_resume_initialization_and_assets_unchanged']='PASS'
    allowed={f'code/RSmol/{PACKAGE.name}/{n}' for n in ('contract.py','initialization.py','model.py','preflight.py','README.md')}
    allowed.add(WRAPPER.relative_to(ROOT).as_posix())
    for name,value in prior['files'].items():
        if name not in allowed:assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==value,name
    checks['only_authorized_initialization_changes_original498_math_data_train_unchanged']='PASS'
    fix=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_reinit214_noinit_before.json').read_text(encoding='utf-8'))
    fix_allowed={f'code/RSmol/{PACKAGE.name}/{n}' for n in ('initialization.py','README.md')}
    for name,value in fix['files'].items():
        if name not in fix_allowed:assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==value,name
    loader=(PACKAGE/'initialization.py').read_text(encoding='utf-8')
    assert loader.index('validate_tensors(native)')<loader.index('core=install(model.text_model.model)')
    assert loader.index("model.load_state_dict({n.removeprefix('audio_lm.'):state[n] for n in native}")<loader.index('core=install(model.text_model.model)')
    checks['noinit_fix_only_loader_native_tensors_before_unchanged_mesh_install']='PASS'
    dtype_before=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_reinit214_dtype_before.json').read_text(encoding='utf-8'))
    for name,value in dtype_before['files'].items():
        if name not in fix_allowed:assert hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==value,name
    assert loader.index('model.float()')<loader.index("native={'audio_lm.'+n:v")<loader.index('validate_tensors(native)')
    checks['bf16_config_target_normalized_to_fp32_before_source_validation']='PASS'
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    paths=[*PACKAGE.rglob('*'),*DELIVERY.glob('*'),WRAPPER,*ROOT.glob('tests/*samsone356m_acoustic_bodylast_qnorm*.py')]
    sources={}
    for path in paths:
        if not path.is_file() or '__pycache__' in path.parts:continue
        sources[path.relative_to(ROOT).as_posix()]=sha(path)
        if path.suffix=='.py':ast.parse(path.read_text(encoding='utf-8'),feature_version=(3,10))
        if path.suffix in ('.py','.sh'):assert path.read_bytes().endswith(b'\n'),path
        if path.suffix=='.sh':
            assert b'\r' not in path.read_bytes(),path
            subprocess.run([bash,'-n',str(path)],check=True)
        if path.suffix=='.md':
            for block in re.findall(r'```bash\n(.*?)```',path.read_text(encoding='utf-8'),re.S):subprocess.run([bash,'-n'],input=block,text=True,check=True)
    preview=subprocess.run([bash,str(WRAPPER),'--check-args','--output-dir','/tmp/acoustic qnorm with spaces'],text=True,capture_output=True,check=True).stdout
    for expected in ('experiment=ACOUSTIC_BODYLAST_QNORM schema=498 seed=1234 text_epochs=original,uniform24',
        'physical32 logical47 slots5 routers6 params373854 acoustic345024 heads4x32 queryRMSNorm BODY_LAST_ONLY same_position_injection learned_output_inherited native50 acoustic150',
        'step214_model_only_init inherit_all_routers_acoustic no_rezero new_optimizer_schedule_rng_cursor step0',
        'queue=pdgpu-3090 cpus=64 memory=256G gpus=8 nodes=1','GBS128 micro4 GA4','acoustic2e-4 seven_named_groups',
        'projector3e-5 LM5e-5 routers1e-4','output_root=/tmp/acoustic qnorm with spaces',c.DEFAULT_DATA,c.DEFAULT_CHECKPOINT):
        assert expected in preview,(expected,preview)
    wrapper=WRAPPER.read_text(encoding='utf-8')
    assert c.ROUTE+'/index_cache' in wrapper and 'log/'+NAME in wrapper and 's356-ablast-s2-' in wrapper
    for name in ('run.sh','staging.py'):assert PREFIX in (PACKAGE/name).read_text(encoding='utf-8')
    checks['python310_ast_bash_readmes_actual_preview_resources_and_private_paths']='PASS'
    protected=json.loads((DELIVERY/'parent_sources.json').read_text(encoding='utf-8'))['files']
    changed=[name for name,value in protected.items() if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=value]
    assert not changed,changed
    checks['all_existing_sources_preserved']='PASS'
    report=json.loads((ROOT/'audit_reports/samsone356m_acoustic_bodylast_qnorm_validation.json').read_text(encoding='utf-8'))['latest']
    assert report['status']=='PASS_LOCAL_CPU' and not report['skipped'] and not report['selected_tests']
    assert report['source_stable_during_tests'] and not report['protected_changed']
    assert not report['unexpected_reinit_changes']
    assert not report['unexpected_noinit_fix_changes']
    assert not report['unexpected_dtype_fix_changes']
    for name,value in report['source_raw_sha256'].items():assert sha(ROOT/name)==value,('changed after tests',name)
    assert report['code_identity']==c.code_identity()
    checks['complete_cpu_suite_current_source_identity']='PASS'
    entries=(DELIVERY/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(entries)==len(set(entries))
    missing=[name for name in entries if not (ROOT/name).is_file() and name!='audit_reports/samsone356m_acoustic_bodylast_qnorm_delivery.json']
    assert not missing,missing
    assert set(sources).issubset(entries),set(sources)-set(entries)
    assert set(protected).issubset(entries),set(protected)-set(entries)
    ignored=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(entries)+'\n',text=True,capture_output=True,cwd=ROOT)
    assert ignored.returncode==1,(ignored.stdout,ignored.stderr)
    checks['sync_inventory_complete_and_not_ignored']='PASS'
    metadata=json.loads((DELIVERY/'rm_before.json').read_text(encoding='utf-8'))
    if 'dtype_fix' in metadata:metadata=metadata['dtype_fix']
    elif 'noinit_fix' in metadata:metadata=metadata['noinit_fix']
    elif 'reinit214' in metadata:metadata=metadata['reinit214']
    before=metadata['before_prepend'];size=before['bytes'];entry=metadata['entry_bytes'];raw=(ROOT/'RM.md').read_bytes()
    assert hashlib.sha256(raw[-size:]).hexdigest()==before['sha256'],'RM history changed'
    assert hashlib.sha256(raw[-size-entry:-size]).hexdigest()==metadata['entry_sha256'],'RM entry changed'
    diff=subprocess.run(['git','diff','--check','--','RM.md'],cwd=ROOT,text=True,capture_output=True)
    assert diff.returncode==0,(diff.stdout,diff.stderr)
    checks['rm_history_bytes_preserved']='PASS'
    result=dict(status='PASS_LOCAL_DELIVERY',checks=checks,validation={k:report[k] for k in ('status','tests','skipped','seconds','code_identity')},
        protected_files=len(protected),protected_changed=changed,sync_paths=len(entries),preview=preview,new_source_raw_sha256=sources,
        rm_history_bytes_preserved=True,production_checkpoint='NOT_READ',production_audio='NOT_READ',cuda_nccl='NOT_RUN',remote_vc='NOT_SUBMITTED')
    (ROOT/'audit_reports/samsone356m_acoustic_bodylast_qnorm_delivery.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:result[k] for k in ('status','checks','protected_files','sync_paths')}),flush=True)


if __name__=='__main__':main()
