"""One-time, sequential isolated copy builder; never edits a reference package."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'code/RSmol'
INDEX = CODE / 'samsone356m_mesh_slot_ablation'
BASE_PACKAGE = 'samsone356m_mesh_l14_28x2'
BIASES = {
    4: {
        'write_pre': [0.,5.,0.,0.], 'read_pre': [0.,4.8,-2.5,-2.5],
        'write_0': [0.,0.,5.,0.], 'read_0': [0.,4.8,1.85,-2.],
        'write_1': [0.,0.,0.,5.], 'read_final': [-.5,-.5,4.,1.5],
    },
    6: {
        'write_pre': [0.,5.,0.,0.,-.6,-.8], 'read_pre': [0.,4.8,-2.5,-2.5,-3.1,-3.3],
        'write_0': [0.,0.,5.,0.,-.8,-.6], 'read_0': [0.,4.8,1.85,-2.,-2.8,-2.6],
        'write_1': [0.,0.,0.,5.,-.6,-.8], 'read_final': [-.5,-.5,4.,1.5,-1.1,-1.3],
    },
}
B4_SAFER = {
    'write_pre':[0.,5.5,0.,0.], 'read_pre':[0.,5.2,-3.,-3.],
    'write_0':[0.,0.,5.5,0.], 'read_0':[0.,5.,1.5,-2.5],
    'write_1':[0.,0.,0.,5.5], 'read_final':[-1.,-1.,4.2,1.2],
}


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def protect():
    if (INDEX/'parent_sources.json').exists():
        return
    paths = set()
    for name in (BASE_PACKAGE, BASE_PACKAGE+'_stage2'):
        paths.update(p for p in (CODE/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
        paths.add(CODE/('run_'+name+'_3090.sh'))
        for line in (CODE/name/'sync_files.txt').read_text(encoding='utf-8').splitlines():
            p=ROOT/line
            if p.is_file() and p.name!='RM.md': paths.add(p)
    for name in ('test_samsone356m_mesh.py','test_samsone356m_mesh_stage2.py',
                 'samsone356m_mesh_aggressive_stage2_cpu_worker.py',
                 'validate_samsone356m_mesh_aggressive_stage2.py'):
        paths.add(ROOT/'tests'/name)
    write(INDEX/'parent_sources.json',json.dumps({'files':{
        p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)}},indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes()
    write(INDEX/'rm_before.json',json.dumps({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


def build(slots, stage):
    protect()
    old=BASE_PACKAGE+('_stage2' if stage==2 else '')
    name=BASE_PACKAGE+f'_{slots}slot'+('_stage2' if stage==2 else '')
    parent=BASE_PACKAGE+f'_{slots}slot'
    dest=CODE/name
    if dest.exists(): raise ValueError('refusing to overwrite '+str(dest))
    if stage==2 and not (CODE/parent/'contract.py').is_file():
        raise ValueError('implement and check same-slot Stage1 first')
    schema={(4,1):458,(4,2):459,(6,1):460,(6,2):461}[slots,stage]
    parent_schema=schema-1
    tag=f'MESH_B{slots}_STAGE{stage}'
    params=6*961*slots
    old_route=old+'_5slot_fp32_2epochs_gbs128_v1'
    route=name+'_fp32_2epochs_gbs128_v1'
    staging_old='samsone356m_mesh_stage2_' if stage==2 else 'samsone356m_mesh_'
    staging_new=f'samsone356m_mesh_b{slots}_s{stage}_'

    def rename(text):
        return text.replace(old_route,'__VARIANT_ROUTE__').replace(old,name).replace('__VARIANT_ROUTE__',route)

    for source in sorted((CODE/old).rglob('*')):
        if not source.is_file() or '__pycache__' in source.parts: continue
        relative=source.relative_to(CODE/old)
        if source.name in ('README.md','sync_files.txt','parent_sources.json'): continue
        if source.suffix not in ('.py','.json','.sh'): continue
        if source.suffix=='.json':
            target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes());continue
        text=rename(source.read_text(encoding='utf-8'))
        if source.name=='contract.py':
            text=text.replace('five-slot',f'{slots}-slot').replace(f'SCHEMA = {454 if stage==2 else 451}',f'SCHEMA = {schema}')
            start=text.index('ROUTER_INIT_BIAS = {');end=text.index('\nPEAKS =',start)
            safer=(slots,stage)==(4,1)
            bias_name='ROUTER_INIT_BIAS_B4_SAFER' if safer else f'ROUTER_INIT_BIAS_B{slots}'
            bias='\n'.join(f'    {key!r}: {value!r},' for key,value in (B4_SAFER if safer else BIASES[slots]).items())
            alias='ROUTER_INIT_BIAS_B4 = ROUTER_INIT_BIAS_B4_SAFER\n' if safer else ''
            text=text[:start]+f'MEMORY_SLOTS = {slots}\nROUTER_COUNT = 6\nADDED_ROUTER_PARAMETERS = ROUTER_COUNT * (960 + 1) * MEMORY_SLOTS\nSTAGE = {tag!r}\n{bias_name} = {{\n{bias}\n}}\n{alias}ROUTER_INIT_BIAS = {bias_name}\n'+text[end:]
            text=text.replace('memory_slots=5,router_count=6,added_parameters=28830',
                              'memory_slots=MEMORY_SLOTS,router_count=ROUTER_COUNT,added_parameters=ADDED_ROUTER_PARAMETERS')
            text=text.replace('[B,5,T,960]',f'[B,{slots},T,960]').replace('all five slots writable',f'all {slots} slots writable')
            if stage==2:
                text=re.sub(r'^DEFAULT_CHECKPOINT = .*$', 'DEFAULT_CHECKPOINT = None  # --checkpoint is mandatory; no implicit five-slot source',text,flags=re.M)
                text=text.replace('completed original MeSH schema451/step23086',f'completed B{slots} Stage1 schema{parent_schema}/step23086')
                text=text.replace("ROOT/'samsone356m_mesh_l14_28x2/contract.py'",f"ROOT/'{parent}/contract.py'")
        elif source.name=='recurrent.py':
            text=text.replace('five transient slots',f'{slots} transient slots')
            text=text.replace('TRACE,ROUTER_INIT_BIAS','TRACE,ROUTER_INIT_BIAS,MEMORY_SLOTS')
            text=text.replace('native.config.hidden_size,5,bias=True','native.config.hidden_size,MEMORY_SLOTS,bias=True')
            text=text.replace('for _ in range(4)','for _ in range(MEMORY_SLOTS-1)')
        elif source.name=='model.py':
            text=text.replace('TRACE, ROUTER_INIT_BIAS','TRACE, ROUTER_INIT_BIAS, MEMORY_SLOTS, ROUTER_COUNT, ADDED_ROUTER_PARAMETERS')
            text=text.replace('!= 6:', '!= ROUTER_COUNT:').replace('!= 28830:', '!= ADDED_ROUTER_PARAMETERS:')
            needle='        for name, param in self.named_parameters():'
            text=text.replace(needle,
                '        for router in core.routers.values():\n'
                '            if tuple(router.weight.shape) != (MEMORY_SLOTS, core.config.hidden_size) or tuple(router.bias.shape) != (MEMORY_SLOTS,):\n'
                '                raise ValueError("router shape differs from slot contract")\n'+needle,1)
        elif source.name=='optimization.py':
            text=text.replace('lr_at,ROUTER_INIT_BIAS','lr_at,ROUTER_INIT_BIAS,MEMORY_SLOTS,ROUTER_COUNT')
            text=text.replace('(6,7)','(ROUTER_COUNT,MEMORY_SLOTS+2)').replace('row[:5]','row[:MEMORY_SLOTS]').replace('row[5]','row[MEMORY_SLOTS]')
        elif source.name=='checkpoint.py':
            text=text.replace('ROUTE, SCHEMA, cursor','ROUTE, SCHEMA, STAGE, cursor')
            text=text.replace('"MESH_STAGE2"' if stage==2 else '"MESH"','STAGE')
            text=text.replace('checkpoint MeSH Stage2 differs' if stage==2 else 'checkpoint MeSH stage differs',f'checkpoint B{slots} Stage{stage} differs')
        elif source.name=='stage1_source.py':
            text=text.replace('from samsone356m_mesh_l14_28x2.contract import',f'from {parent}.contract import')
            text=text.replace('SCHEMA as PARENT_SCHEMA,','SCHEMA as PARENT_SCHEMA,STAGE as PARENT_STAGE,')
            text=text.replace("saved.get('stage')!='MESH'","saved.get('stage')!=PARENT_STAGE")
            text=text.replace('original MeSH schema451',f'B{slots} Stage1 schema{parent_schema}')
            text=text.replace('from original MeSH final23086',f'from B{slots} Stage1 final23086')
        elif source.name=='preflight.py' and stage==2:
            text=text.replace('DEFAULT_CHECKPOINT,DEFAULT_BASE_CHECKPOINT','DEFAULT_BASE_CHECKPOINT')
            text=text.replace("p.add_argument('--checkpoint',type=Path,default=Path(DEFAULT_CHECKPOINT))",
                f"p.add_argument('--checkpoint',type=Path,required=True,help='explicit B{slots} Stage1 final model--step-23086.ckpt')")
            text=text.replace('    import torch\n    from samsone_stage1.common',
                "    if not getattr(args,'checkpoint',None):\n        raise ValueError('explicit same-slot Stage1 --checkpoint is required')\n    import torch\n    from samsone_stage1.common",1)
        if source.name=='staging.py':
            text=text.replace(staging_old,staging_new)
        elif source.name=='run.sh':
            text=text.replace('/dev/shm/'+staging_old,'/dev/shm/'+staging_new)
        if source.name=='preflight.py':
            text=text.replace('[356M-MeSH-Stage2]',f'[356M-MeSH-B{slots}-Stage2]').replace('[356M-MeSH]',f'[356M-MeSH-B{slots}-Stage1]')
        write(dest/relative,text)

    shell=rename((CODE/('run_'+old+'_3090.sh')).read_text(encoding='utf-8'))
    shell=shell.replace('slots5 routers6 params28830',f'slots{slots} routers6 params{params}')
    if (slots,stage)==(4,1):
        shell=shell.replace('if [[ $CHECK == 1 ]]; then',"if [[ $CHECK == 1 ]]; then\n  printf 'router_init=ROUTER_INIT_BIAS_B4_SAFER\\n'")
    shell=shell.replace('s356-mesh-s2-',f's356-mesh-b{slots}-s2-') if stage==2 else shell.replace('s356-mesh-',f's356-mesh-b{slots}-s1-')
    if stage==2:
        shell=re.sub(r'^CHECKPOINT=.*$','CHECKPOINT=""',shell,flags=re.M)
        shell=shell.replace('[--checkpoint STAGE1_FINAL]',f'--checkpoint B{slots}_STAGE1_FINAL_23086')
        needle='RUN_TAG=$(date +%Y%m%d_%H%M%S%N)'
        shell=shell.replace(needle,
            f'[[ -n "$CHECKPOINT" ]] || {{ echo "required: --checkpoint <B{slots} Stage1 final model--step-23086.ckpt>" >&2; exit 2; }}\n'+needle)
    write(CODE/('run_'+name+'_3090.sh'),shell)

    test_old='test_samsone356m_mesh'+('_stage2' if stage==2 else '')
    test_name=f'test_samsone356m_mesh_b{slots}_stage{stage}'
    worker_name=f'samsone356m_mesh_b{slots}_stage{stage}_cpu_worker'
    test=rename((ROOT/'tests'/(test_old+'.py')).read_text(encoding='utf-8'))
    if stage==2:
        test=test.replace('from samsone356m_mesh_l14_28x2 import checkpoint as pc',f'from {parent} import checkpoint as pc')
        test=test.replace('from test_samsone356m_mesh import tiny_bundle as source_bundle',f'from test_samsone356m_mesh_b{slots}_stage1 import tiny_bundle as source_bundle')
    test=test.replace('for _ in range(4)',f'for _ in range({slots-1})')
    test=test.replace('five_slot',f'{slots}_slot').replace('28830',str(params)).replace('(5,960)',f'({slots},960)').replace('slots5',f'slots{slots}')
    test=test.replace('samsone356m_mesh_stage2_cpu_worker.py' if stage==2 else 'samsone356m_mesh_cpu_worker.py',worker_name+'.py')
    test=test.replace("for v in routes.values():self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)",
        f"for v in routes.values():\n            self.assertEqual(len(v['mean_probabilities']),{slots})\n            self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)")
    if stage==1:
        # Exercise actual micro4/GA4 and empty-rank epoch tail, as in production.
        test=test.replace('f=fixture(self.folder,17);index=', 'f=fixture(self.folder,33);index=')
        test=test.replace('g=contract.geometry(17,2,2,4)','g=contract.geometry(33,2,4,4)').replace("report['total_training_rows'],34","report['total_training_rows'],66")
    else:
        test=test.replace("[bash,str(wrapper),'--check-args']","[bash,str(wrapper),'--checkpoint','/explicit/B%d/model--step-23086.ckpt','--check-args']"%slots)
        test=test.replace("'test',binaries.as_posix(),wrapper.as_posix(),*args]", "'test',binaries.as_posix(),wrapper.as_posix(),'--checkpoint','/explicit/B%d/model--step-23086.ckpt',*args]"%slots)
    write(ROOT/'tests'/(test_name+'.py'),test)
    worker=(ROOT/'tests/samsone356m_mesh_aggressive_stage2_cpu_worker.py').read_text(encoding='utf-8')
    worker=worker.replace('test_samsone356m_mesh_aggressive_stage2',test_name).replace('samsone356m_mesh_l14_28x2_aggressive_init_stage2',name)
    write(ROOT/'tests'/(worker_name+'.py'),worker)
    write(dest/'README.md',f'''# Samsone356M MeSH B{slots} Stage {stage}\n\n独立 schema {schema}，stage `{tag}`，route `{route}`。\n\n复制自 `{old}`；只改变记忆槽数量、用户指定初始 bias 和独立运行身份。\n\n提交命令（远程 RSLAM 仓库根目录）：\n\n```bash\nbash code/RSmol/run_{name}_3090.sh'''+(f' --checkpoint "/ABSOLUTE/B{slots}_STAGE1_RUN/formal/checkpoints/model--step-23086.ckpt"' if stage==2 else '')+'''\n```\n\n完整配方、两阶段来源和恢复要求见 `../samsone356m_mesh_slot_ablation/README.md`。\n''')
    print(json.dumps(dict(package=name,schema=schema,stage=tag,memory_slots=slots,router_parameters=params)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slots',type=int,choices=(4,6),required=True)
    p.add_argument('--stage',type=int,choices=(1,2),required=True)
    a=p.parse_args();build(a.slots,a.stage)
