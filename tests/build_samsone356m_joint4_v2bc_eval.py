"""Create the isolated two-architecture/four-checkpoint evaluator once."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
NAME='samsone356m_joint4_v2bc_eval'
PARENT='samsone356m_e3e4_eval'


def main():
    package=CODE/NAME
    if package.exists():raise ValueError('destination exists; builder never overwrites')
    package.mkdir()
    for path in (CODE/PARENT).iterdir():
        if path.suffix in ('.py','.sh') and path.name not in ('provenance.py','acoustic.py'):
            value=path.read_text(encoding='utf-8').replace(PARENT,NAME).replace('_e3e4_eval_model','_joint4_v2bc_eval_model')
            (package/path.name).write_text(value,encoding='utf-8',newline='\n')
    (CODE/f'run_{NAME}_3090.sh').write_text((CODE/f'run_{PARENT}_3090.sh').read_text(encoding='utf-8').replace(PARENT,NAME),encoding='utf-8',newline='\n')
    sys.path.insert(0,str(CODE))
    definitions={'v2b':'formal_20261224_152844107469485','v2c':'formal_20261224_171031235615635'}
    contracts={};files=set(json.loads((CODE/PARENT/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    files.update(p.relative_to(ROOT).as_posix() for p in (CODE/PARENT).iterdir() if p.is_file())
    files.add(f'code/RSmol/run_{PARENT}_3090.sh')
    for variant,run in definitions.items():
        producer='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_'+variant
        contract=importlib.import_module(producer+'.contract')
        contracts[variant]=dict(package=producer,run=run,route=contract.ROUTE,schema=contract.SCHEMA,stage=contract.STAGE,
            recipe=contract.RECIPE,geometry=contract.geometry(272824),training_code=contract.code_identity(),
            published_sha256=contract.PUBLISHED_SHA256)
        for folder in (CODE/producer,CODE/(producer+'_delivery')):
            if folder.exists():files.update(p.relative_to(ROOT).as_posix() for p in folder.rglob('*')
                if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.txt','.sh','.md'))
        files.add(f'code/RSmol/run_{producer}_3090.sh')
        files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob('*samsone356m_repool_joint4_'+variant+'*.py'))
    files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob('*samsone356m_e3e4_eval*.py'))
    (package/'contracts.json').write_text(json.dumps(contracts,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    manifest={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(files)}
    (package/'parent_sources.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n',encoding='utf-8',newline='\n')
    rm=(ROOT/'RM.md').read_bytes()
    (package/'rm_before.json').write_text(json.dumps(dict(bytes=len(rm),sha256=hashlib.sha256(rm).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status='ISOLATED_SCAFFOLD_CREATED',protected_sources=len(manifest))))


if __name__=='__main__':main()
