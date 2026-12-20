"""Sequential isolated L3/B6 copy builder; existing training sources stay unchanged."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
INDEX=CODE/'samsone356m_mesh_l3_b6'
OLD='samsone356m_mesh_l14_28x2_6slot'
NEW='samsone356m_mesh_l14_28x3_6slot'
BIASES={
    'write_pre':[0.,5.,0.,0.,0.,0.],
    'read_pre':[0.,4.8,-2.5,-2.5,-2.5,-2.5],
    'write_0':[0.,0.,5.,0.,0.,0.],
    'read_0':[0.,4.8,1.85,-2.,-2.,-2.],
    'write_1':[0.,0.,0.,5.,0.,0.],
    'read_1':[0.,4.8,1.2,1.85,-2.,-2.],
    'write_2':[0.,0.,0.,0.,5.,0.],
    'read_final':[-.5,-.5,4.,1.4,1.1,-.5],
}


def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text,encoding='utf-8',newline='\n')


def protect():
    if (INDEX/'parent_sources.json').exists():return
    paths={ROOT/n for n in (CODE/'samsone356m_mesh_slot_ablation/sync_files.txt').read_text(encoding='utf-8').splitlines() if n!='RM.md' and (ROOT/n).is_file()}
    for stage in (1,2):
        paths.update(ROOT/'tests'/n for n in (f'test_samsone356m_mesh_b6_stage{stage}.py',f'samsone356m_mesh_b6_stage{stage}_cpu_worker.py'))
    write(INDEX/'parent_sources.json',json.dumps({'files':{
        p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}},indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes()
    write(INDEX/'rm_before.json',json.dumps({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


def build(stage):
    protect()
    old=OLD+('_stage2' if stage==2 else '')
    name=NEW+('_stage2' if stage==2 else '')
    dest=CODE/name
    if dest.exists():raise ValueError('refusing to overwrite '+str(dest))
    if stage==2 and not (CODE/NEW/'contract.py').is_file():raise ValueError('implement and check L3 Stage1 first')
    schema=461+stage;tag=f'MESH_L3_B6_STAGE{stage}'
    def rename(text):return text.replace(OLD,NEW)
    for source in sorted((CODE/old).rglob('*')):
        if not source.is_file() or '__pycache__' in source.parts:continue
        if source.name in ('README.md','parent_sources.json','sync_files.txt'):continue
        if source.suffix not in ('.py','.json','.sh'):continue
        target=dest/source.relative_to(CODE/old)
        if source.suffix=='.json':
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes());continue
        text=rename(source.read_text(encoding='utf-8'))
        if source.name=='contract.py':
            text=text.replace(f'SCHEMA = {459+stage}',f'SCHEMA = {schema}')
            text=text.replace('TRACE = tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32))',
                'LOOPS = 3\nTRACE = tuple(range(13))+tuple(range(13,28))*LOOPS+tuple(range(28,32))\nLOGICAL_LAYERS = len(TRACE)')
            text=text.replace('ROUTER_COUNT = 6','ROUTER_COUNT = 8').replace(f"STAGE = 'MESH_B6_STAGE{stage}'",f'STAGE = {tag!r}')
            start=text.index('ROUTER_INIT_BIAS_B6 = {');end=text.index('\nPEAKS =',start)
            bias='\n'.join(f'    {key!r}: {value!r},' for key,value in BIASES.items())
            text=text[:start]+'ROUTER_INIT_BIAS_L3_B6 = {\n'+bias+'\n}\nROUTER_INIT_BIAS = ROUTER_INIT_BIAS_L3_B6\n'+text[end:]
            text=text.replace('logical_layers=47','logical_layers=LOGICAL_LAYERS').replace('loops=2,','loops=LOOPS,')
            text=text.replace('six independent MeSH routers','eight independent MeSH routers')
            text=text.replace('completed B6 Stage1 schema460','completed L3 B6 Stage1 schema462')
        elif source.name=='recurrent.py':
            text=text.replace('six routers','eight routers').replace('TRACE,ROUTER_INIT_BIAS,MEMORY_SLOTS','TRACE,ROUTER_INIT_BIAS,MEMORY_SLOTS,LOOPS')
            text=text.replace('for loop in range(2):','for loop in range(LOOPS):')
            text=text.replace("read_name='read_0' if loop==0 else 'read_final'", "read_name=f'read_{loop}' if loop+1<LOOPS else 'read_final'")
            text=text.replace('MeSH47','MeSH62')
        elif source.name=='model.py':
            text=text.replace('six independent MeSH routers','eight independent MeSH routers')
            text=text.replace('mesh_logical_layers=47','mesh_logical_layers=len(TRACE)').replace('MeSH47','MeSH62')
        elif source.name=='checkpoint.py':
            text=text.replace(f'checkpoint B6 Stage{stage} differs',f'checkpoint L3 B6 Stage{stage} differs')
        elif source.name=='stage1_source.py':
            text=text.replace('B6 Stage1','L3 B6 Stage1').replace('schema460','schema462')
        elif source.name=='preflight.py':
            text=text.replace('MeSH-B6-Stage','MeSH-L3-B6-Stage').replace('independent six-router','independent eight-router')
            text=text.replace('explicit B6 Stage1','explicit L3 B6 Stage1').replace('explicit same-slot Stage1','explicit L3 B6 Stage1')
        if source.name=='staging.py':
            text=text.replace(f'samsone356m_mesh_b6_s{stage}_',f'samsone356m_mesh_l3_b6_s{stage}_')
        elif source.name=='run.sh':
            text=text.replace(f'/dev/shm/samsone356m_mesh_b6_s{stage}_',f'/dev/shm/samsone356m_mesh_l3_b6_s{stage}_')
        write(target,text)
    shell=rename((CODE/('run_'+old+'_3090.sh')).read_text(encoding='utf-8'))
    shell=shell.replace('L14-28x2','L14-28x3')
    shell=shell.replace('logical47 slots6 routers6 params34596','logical62 slots6 routers8 params46128')
    shell=shell.replace(f's356-mesh-b6-s{stage}-',f's356-mesh-l3b6-s{stage}-')
    shell=shell.replace('B6_STAGE1_FINAL_23086','L3_B6_STAGE1_FINAL_23086').replace('<B6 Stage1 final','<L3 B6 Stage1 final')
    label='router_init=ROUTER_INIT_BIAS_L3_B6' if stage==1 else 'initialization=L3_B6_Stage1_final23086_model_only'
    shell=shell.replace('if [[ $CHECK == 1 ]]; then',f"if [[ $CHECK == 1 ]]; then\n  printf '{label}\\n'")
    write(CODE/('run_'+name+'_3090.sh'),shell)
    old_test=f'test_samsone356m_mesh_b6_stage{stage}'
    new_test=f'test_samsone356m_mesh_l3_b6_stage{stage}'
    test=rename((ROOT/'tests'/(old_test+'.py')).read_text(encoding='utf-8'))
    test=test.replace('test_samsone356m_mesh_b6_stage1','test_samsone356m_mesh_l3_b6_stage1')
    test=test.replace(f'samsone356m_mesh_b6_stage{stage}_cpu_worker.py',f'samsone356m_mesh_l3_b6_stage{stage}_cpu_worker.py')
    test=test.replace('for i in range(2):','for i in range(3):')
    test=test.replace("'read_0' if i==0 else 'read_final'","f'read_{i}' if i<2 else 'read_final'")
    test=test.replace('len({id(r) for r in core.routers.values()}),6','len({id(r) for r in core.routers.values()}),8')
    test=test.replace('34596','46128').replace('physical32 logical47 slots6 routers6','L14-28x3 physical32 logical62 slots6 routers8')
    write(ROOT/'tests'/(new_test+'.py'),test)
    worker=rename((ROOT/'tests'/f'samsone356m_mesh_b6_stage{stage}_cpu_worker.py').read_text(encoding='utf-8'))
    worker=worker.replace(old_test,new_test)
    write(ROOT/'tests'/f'samsone356m_mesh_l3_b6_stage{stage}_cpu_worker.py',worker)
    write(dest/'README.md',f'''# Samsone356M MeSH L3 B6 Stage {stage}\n\n独立 schema{schema} / {tag}，32物理层、62次逻辑执行、6槽、8router、46128新增参数。\n\n从 `{old}` 复制隔离，Core固定 `layers[13:28]` 三遍共享。完整配方与两阶段提交、恢复说明见 `../samsone356m_mesh_l3_b6/README.md`。\n\n```bash\nbash code/RSmol/run_{name}_3090.sh'''+(' --checkpoint "/ABSOLUTE/L3_B6_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"' if stage==2 else '')+'\n```\n')
    print(json.dumps(dict(package=name,schema=schema,stage=tag,logical_layers=62,routers=8,added_parameters=46128)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=int,choices=(1,2),required=True)
    build(p.parse_args().stage)
