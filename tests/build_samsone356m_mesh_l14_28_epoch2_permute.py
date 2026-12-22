"""Copy T2 into an isolated L14-28x2 epoch-two permutation training route."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
PARENT=CODE/'samsone356m_t2_mesh_l14_24_epoch2_permute'
NAME='samsone356m_mesh_l14_28x2_epoch2_permute'
PACKAGE=CODE/NAME
DELIVERY=CODE/(NAME+'_delivery')
WRAPPER=CODE/('run_'+NAME+'_3090.sh')
SCHEMA=495
STAGE='MESH_L14_28_EPOCH2_PERMUTE_DIRECT_S2'
EXPERIMENT='MESH_L14_28_EPOCH2_PERMUTE'
PREFIX='samsone356m_mesh_l14_28_epoch2_s2_'


def build():
    if PACKAGE.exists() or WRAPPER.exists() or DELIVERY.exists():raise ValueError('refusing to overwrite an existing delivery')
    for path in CODE.glob('*/contract.py'):
        if re.search(r'^SCHEMA\s*=\s*'+str(SCHEMA)+r'\b',path.read_text(encoding='utf-8'),re.M):raise ValueError('schema occupied: '+str(path))
    protected=set()
    old=json.loads((CODE/'samsone356m_epoch2_permute_seed_ablation/parent_sources.json').read_text(encoding='utf-8'))
    protected.update(ROOT/name for name in old['files'])
    names=('samsone356m_t1_nonloop_epoch2_permute',PARENT.name,'samsone356m_t3_mesh_l14_24_seed2026',
        'samsone356m_t4_nonloop_seed2026','samsone356m_mesh_l14_28x2_stage2_from_released',
        'samsone356m_epoch2_permute_seed_eval')
    for name in names:
        protected.update(p for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        protected.add(CODE/('run_'+name+'_3090.sh'))
    protected.update(ROOT/p for p in (
        'tests/build_samsone356m_epoch2_ablation.py','tests/test_samsone356m_epoch2_ablation.py',
        'tests/validate_samsone356m_epoch2_ablation.py','tests/samsone356m_epoch2_cpu_worker.py',
        'tests/samsone356m_epoch2_view_template.py','tests/validate_samsone356m_mesh_core_range.py'))
    DELIVERY.mkdir()
    files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in sorted(protected)}
    (DELIVERY/'parent_sources.json').write_text(json.dumps(dict(description='Current T1-T4, original released47, existing eval and shared parent sources; normalized LF',files=files),indent=2)+'\n',encoding='utf-8',newline='\n')
    raw=(ROOT/'RM.md').read_bytes()
    (DELIVERY/'rm_before.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    PACKAGE.mkdir()
    for path in PARENT.rglob('*'):
        rel=path.relative_to(PARENT)
        if not path.is_file() or '__pycache__' in rel.parts or path.name in ('README.md','PLAN.md','parent_sources.json','sync_files.txt'):continue
        out=PACKAGE/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
    def put(name,text):(PACKAGE/name).write_text(text,encoding='utf-8',newline='\n')
    text=(PACKAGE/'contract.py').read_text(encoding='utf-8').replace(PARENT.name,NAME)
    text=text.replace('SCHEMA = 492','SCHEMA = '+str(SCHEMA)).replace("STAGE = 'T2_DIRECT_S2'",f"STAGE = '{STAGE}'")
    text=text.replace('CORE_START, CORE_STOP = 13, 24','CORE_START, CORE_STOP = 13, 28')
    text=text.replace('LOGICAL_LAYERS = 43','LOGICAL_LAYERS = 47')
    text=text.replace('core_start_layer=14,core_end_layer=24','core_start_layer=14,core_end_layer=28')
    text=text.replace('experiment_id="T2"',f'experiment_id="{EXPERIMENT}"')
    put('contract.py',text)
    for name in ('model.py','recurrent.py'):
        put(name,(PACKAGE/name).read_text(encoding='utf-8').replace('MeSH l14_24 trajectory','MeSH l14_28 trajectory'))
    put('preflight.py',(PACKAGE/'preflight.py').read_text(encoding='utf-8').replace('[T2-MeSH-L14-24]','[MeSH-L14-28-Epoch2-Permute]'))
    put('staging.py',(PACKAGE/'staging.py').read_text(encoding='utf-8').replace('samsone356m_t2_s2_',PREFIX))
    put('run.sh',(PACKAGE/'run.sh').read_text(encoding='utf-8').replace(PARENT.name,NAME).replace('samsone356m_t2_s2_',PREFIX))
    text=(CODE/('run_'+PARENT.name+'_3090.sh')).read_text(encoding='utf-8').replace(PARENT.name,NAME)
    text=text.replace('experiment=T2 schema=492',f'experiment={EXPERIMENT} schema={SCHEMA}')
    text=text.replace('L14-24x2 physical32 logical43','L14-28x2 physical32 logical47')
    text=text.replace('s356-t2-s2-','s356-l14-28-e2p-')
    WRAPPER.write_text(text,encoding='utf-8',newline='\n')
    print(json.dumps(dict(created=NAME,schema=SCHEMA,stage=STAGE,core=[14,28],loops=2,logical_layers=47,seed=1234,epoch2='same as T2')))


if __name__=='__main__':build()
