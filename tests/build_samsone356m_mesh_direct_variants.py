"""Bind the three existing public launchers to isolated direct-S2 runtimes."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
INDEX=CODE/'samsone356m_mesh_direct_s2_variants'
REFERENCE='samsone356m_mesh_l14_28x2_stage2_from_released'
VARIANTS={
    'l2_b4':dict(base='samsone356m_mesh_l14_28x2_4slot',slots=4,loops=2,routers=6,schema=464,bias='ROUTER_INIT_BIAS_B4_SAFER'),
    'l2_b6':dict(base='samsone356m_mesh_l14_28x2_6slot',slots=6,loops=2,routers=6,schema=465,bias='ROUTER_INIT_BIAS_B6'),
    'l3_b6':dict(base='samsone356m_mesh_l14_28x3_6slot',slots=6,loops=3,routers=8,schema=466,bias='ROUTER_INIT_BIAS_L3_B6'),
}
for key,v in VARIANTS.items():
    v.update(package=v['base']+'_stage2_from_released',entry='run_'+v['base']+'_3090.sh',
             stage='MESH_'+key.upper()+'_DIRECT_S2',parameters=v['routers']*961*v['slots'],logical=17+15*v['loops'])


def write(path,text):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text,encoding='utf-8',newline='\n')


def mutable_paths():
    paths={CODE/v['entry'] for v in VARIANTS.values()}
    paths.update(CODE/v['base']/'README.md' for v in VARIANTS.values())
    paths.update(CODE/n/'README.md' for n in ('samsone356m_mesh_slot_ablation','samsone356m_mesh_l3_b6'))
    return paths


def protect():
    if (INDEX/'parent_sources.json').exists():return
    allowed=mutable_paths();paths=set()
    for manifest in (CODE/'samsone356m_mesh_l3_b6/sync_files.txt',CODE/REFERENCE/'sync_files.txt',
                     CODE/'samsone356m_mesh_stage2_from_released_eval/sync_files.txt'):
        paths.update(ROOT/n for n in manifest.read_text(encoding='utf-8').splitlines() if (ROOT/n).is_file())
    paths.update(ROOT/'tests'/n for n in ('test_samsone356m_mesh_direct_s2.py','samsone356m_mesh_direct_s2_cpu_worker.py',
        'validate_samsone356m_mesh_direct_s2.py'))
    # Original launcher bytes remain reviewable; only explicitly approved
    # launcher/document paths and RM prepend are excluded from protection.
    write(INDEX/'authorized_changes_before.json',json.dumps({'files':{
        p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(allowed) if p.is_file()}},indent=2)+'\n')
    write(INDEX/'parent_sources.json',json.dumps({'files':{
        p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths) if p not in allowed and p!=ROOT/'RM.md'}},indent=2)+'\n')
    raw=(ROOT/'RM.md').read_bytes()
    write(INDEX/'rm_before.json',json.dumps({'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},indent=2)+'\n')


def bias_values(base):
    tree=ast.parse((CODE/base/'contract.py').read_text(encoding='utf-8'))
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Dict)
        and any(isinstance(t,ast.Name) and t.id.startswith('ROUTER_INIT_BIAS') for t in n.targets))


def build(key):
    protect();v=VARIANTS[key];name=v['package'];dest=CODE/name
    if dest.exists():raise ValueError('refusing to overwrite '+str(dest))
    allowed=json.loads((INDEX/'authorized_changes_before.json').read_text(encoding='utf-8'))['files']
    entry=CODE/v['entry']
    if hashlib.sha256(entry.read_bytes()).hexdigest()!=allowed[entry.relative_to(ROOT).as_posix()]:
        raise ValueError('public launcher changed after snapshot')
    old_route=REFERENCE+'_5slot_fp32_2epochs_gbs128_s1lr_v1'
    route=name+'_fp32_2epochs_gbs128_s1lr_v1'
    def rename(text):return text.replace(old_route,'__DIRECT_ROUTE__').replace(REFERENCE,name).replace('__DIRECT_ROUTE__',route)
    architecture={'recurrent.py','optimization.py'}
    ref_model=(CODE/REFERENCE/'model.py').read_text(encoding='utf-8')
    fresh_build=ref_model[ref_model.index('def build(args, device):'):ref_model.index('\ndef frozen_digest(')]
    fresh_build=fresh_build.replace('mesh_logical_layers=47','mesh_logical_layers=len(TRACE)')
    fresh_build=fresh_build.replace('PUBLISHED_SHA256, identity','PUBLISHED_SHA256, identity, ROUTER_INIT_NAME')
    fresh_build=fresh_build.replace('published_identity=before, fresh_original_routers_initialized=True,',
        'published_identity=before, fresh_original_routers_initialized=True,\n                 fresh_routers_initialized=True, router_init_name=ROUTER_INIT_NAME,')
    for source in sorted((CODE/REFERENCE).rglob('*')):
        if not source.is_file() or '__pycache__' in source.parts:continue
        if source.name in ('README.md','sync_files.txt','parent_sources.json','rm_before.json'):continue
        if source.suffix not in ('.py','.json','.sh'):continue
        target=dest/source.relative_to(CODE/REFERENCE)
        if source.suffix=='.json':
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes());continue
        text=rename(source.read_text(encoding='utf-8'))
        if source.name in architecture:
            text=(CODE/v['base']/source.name).read_text(encoding='utf-8')
        elif source.name=='model.py':
            text=(CODE/v['base']/'model.py').read_text(encoding='utf-8')
            start=text.index('def build(args, device):');end=text.index('\ndef frozen_digest(')
            text=text[:start]+fresh_build+text[end:]
        elif source.name=='contract.py':
            text=text.replace('five-slot',f"{v['slots']}-slot").replace('SCHEMA = 457',f"SCHEMA = {v['schema']}")
            text=text.replace("STAGE = 'MESH_STAGE2_FROM_RELEASED'",f"STAGE = {v['stage']!r}\nENTRYPOINT = {v['entry']!r}")
            start=text.index('TRACE =');end=text.index('\nPEAKS =',start)
            bias='\n'.join(f'    {n!r}: {values!r},' for n,values in bias_values(v['base']).items())
            text=text[:start]+f'''LOOPS = {v['loops']}
MEMORY_SLOTS = {v['slots']}
ROUTER_COUNT = {v['routers']}
ADDED_ROUTER_PARAMETERS = ROUTER_COUNT * (960 + 1) * MEMORY_SLOTS
TRACE = tuple(range(13))+tuple(range(13,28))*LOOPS+tuple(range(28,32))
ROUTER_INIT_NAME = {v['bias']!r}
{v['bias']} = {{
{bias}
}}
ROUTER_INIT_BIAS = {v['bias']}
'''+text[end:]
            text=text.replace('logical_layers=47','logical_layers=len(TRACE)')
            text=text.replace('loops=2,memory_slots=5,router_count=6,added_parameters=28830',
                'loops=LOOPS,memory_slots=MEMORY_SLOTS,router_count=ROUTER_COUNT,added_parameters=ADDED_ROUTER_PARAMETERS')
            text=text.replace('fresh original MeSH routers','fresh configured MeSH routers')
            text=text.replace('[B,5,T,960]',f"[B,{v['slots']},T,960]").replace('all five slots writable',f"all {v['slots']} slots writable")
            text=text.replace('six independent MeSH routers',f"{v['routers']} independent MeSH routers")
            text=text.replace("ROOT/('run_'+PACKAGE.name+'_3090.sh')",'ROOT/ENTRYPOINT')
        elif source.name=='preflight.py':
            text=text.replace('[356M-MeSH-Direct-S2]',f'[356M-MeSH-{key.upper()}-Direct-S2]')
            text=text.replace('fresh original routers','fresh configured routers')
        elif source.name=='smoke.py':
            text=text.replace('longest full retained v4 sequence','longest full sealed S2 sequence')
        elif source.name=='staging.py':
            text=text.replace('samsone356m_mesh_direct_s2_',f'samsone356m_mesh_direct_s2_{key}_')
        elif source.name=='run.sh':
            text=text.replace('run_'+name+'_3090.sh',v['entry'])
            text=text.replace('/dev/shm/samsone356m_mesh_direct_s2_',f'/dev/shm/samsone356m_mesh_direct_s2_{key}_')
        write(target,text)
    shell=rename((CODE/('run_'+REFERENCE+'_3090.sh')).read_text(encoding='utf-8'))
    shell=shell.replace('L14-28x2',f"L14-28x{v['loops']}")
    shell=shell.replace('physical32 logical47 slots5 routers6 params28830',
        f"physical32 logical{v['logical']} slots{v['slots']} routers{v['routers']} params{v['parameters']}")
    shell=shell.replace('if [[ $CHECK == 1 ]]; then',
        f"if [[ $CHECK == 1 ]]; then\n  printf 'runtime={name}\\nrouter_init={v['bias']}\\n'")
    shell=re.sub(r'-j "[^"]*\$RUN_TAG"',f'-j "s356-dir-{key}-$RUN_TAG"',shell)
    write(entry,shell)
    oldtest='test_samsone356m_mesh_direct_s2';newtest=oldtest+'_'+key
    test=rename((ROOT/'tests'/(oldtest+'.py')).read_text(encoding='utf-8'))
    test=test.replace('run_'+name+'_3090.sh',v['entry'])
    test=test.replace('from samsone356m_mesh_l14_28x2 import',f"from {v['base']} import")
    test=test.replace('from samsone356m_mesh_l14_28x2_stage2 import',f"from {v['base']}_stage2 import")
    test=test.replace('samsone356m_mesh_direct_s2_cpu_worker.py',f'samsone356m_mesh_direct_s2_{key}_cpu_worker.py')
    test=test.replace('five_slot',f"{v['slots']}_slot").replace('28830',str(v['parameters']))
    test=test.replace('(5,960)',f"({v['slots']},960)").replace('for _ in range(4)',f"for _ in range({v['slots']-1})")
    test=test.replace('for i in range(2):',f"for i in range({v['loops']}):")
    test=test.replace("'read_0' if i==0 else 'read_final'",f"f'read_{{i}}' if i+1<{v['loops']} else 'read_final'")
    test=test.replace('len({id(r) for r in core.routers.values()}),6',f"len({{id(r) for r in core.routers.values()}}),{v['routers']}")
    test=test.replace('physical32 logical47 slots5 routers6',f"L14-28x{v['loops']} physical32 logical{v['logical']} slots{v['slots']} routers{v['routers']}")
    test=test.replace("for v in routes.values():self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)",
        f"for v in routes.values():\n            self.assertEqual(len(v['mean_probabilities']),{v['slots']})\n            self.assertAlmostEqual(sum(v['mean_probabilities']),1.,places=6)")
    test=test.replace("self.assertEqual((contract.PACKAGE/name).read_bytes(),(s2.PACKAGE/name).read_bytes(),name)",
        "expected=(s2.PACKAGE/name).read_bytes()\n            if name=='smoke.py':expected=expected.replace(b'longest full retained v4 sequence',b'longest full sealed S2 sequence')\n            self.assertEqual((contract.PACKAGE/name).read_bytes(),expected,name)")
    write(ROOT/'tests'/(newtest+'.py'),test)
    worker=rename((ROOT/'tests/samsone356m_mesh_direct_s2_cpu_worker.py').read_text(encoding='utf-8')).replace(oldtest,newtest)
    write(ROOT/'tests'/f'samsone356m_mesh_direct_s2_{key}_cpu_worker.py',worker)
    write(dest/'README.md',f'''# Samsone356M {key.upper()}：发布权重直接训练 S2，Stage1 学习率

现有入口 `code/RSmol/{v['entry']}` 已原地切换到本运行模块。schema{v['schema']} / {v['stage']}，{v['logical']}逻辑层、{v['slots']}槽、{v['routers']}router，初始化 `{v['bias']}`。

```bash
bash code/RSmol/{v['entry']}
```

完整配方、同步/提交和恢复说明见 `../samsone356m_mesh_direct_s2_variants/README.md`。首次从发布模型新开run，不传Stage1 checkpoint或旧resume。
''')
    print(json.dumps(dict(variant=key,package=name,entry=v['entry'],schema=v['schema'],logical=v['logical'],slots=v['slots'],routers=v['routers'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--variant',choices=VARIANTS,required=True)
    build(p.parse_args().variant)
