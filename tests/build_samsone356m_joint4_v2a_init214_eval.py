"""Create an isolated505 init214 evaluator; never overwrite old experiments."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
NAME='samsone356m_joint4_v2a_init214_eval'
PARENT='samsone356m_joint4_v2bc_eval'
PRODUCER='samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4_v2a'


def main():
    package=CODE/NAME
    if package.exists():raise ValueError('destination exists; builder never overwrites')
    package.mkdir()
    for path in (CODE/PARENT).iterdir():
        if path.suffix in ('.py','.sh'):
            value=path.read_text(encoding='utf-8').replace(PARENT,NAME).replace('_joint4_v2bc_eval_model','_joint4_v2a_init214_eval_model')
            (package/path.name).write_text(value,encoding='utf-8',newline='\n')
    (CODE/f'run_{NAME}_3090.sh').write_text((CODE/f'run_{PARENT}_3090.sh').read_text(encoding='utf-8').replace(PARENT,NAME),encoding='utf-8',newline='\n')
    sys.path.insert(0,str(CODE));c=importlib.import_module(PRODUCER+'.contract')
    record=dict(package=PRODUCER,run='formal_20261224_182514223426759',route=c.ROUTE,schema=c.SCHEMA,stage=c.STAGE,
        recipe=c.RECIPE,geometry=c.geometry(272824),training_code=c.code_identity(),source_checkpoint=c.DEFAULT_CHECKPOINT,
        published_sha256=c.PUBLISHED_SHA256)
    (package/'contracts.json').write_text(json.dumps(dict(v2a_init214=record),ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    (package/'source_contract_505_step214.json').write_bytes((CODE/PRODUCER/'source_contract_505_step214.json').read_bytes())
    files=set(json.loads((CODE/PARENT/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    files.update(p.relative_to(ROOT).as_posix() for p in (CODE/PARENT).iterdir() if p.is_file())
    files.add(f'code/RSmol/run_{PARENT}_3090.sh')
    for folder in (CODE/PRODUCER,CODE/(PRODUCER+'_delivery')):
        files.update(p.relative_to(ROOT).as_posix() for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py','.json','.txt','.sh','.md'))
    files.add(f'code/RSmol/run_{PRODUCER}_3090.sh')
    for pattern in ('*samsone356m_joint4_v2bc_eval*.py','*samsone356m_repool_joint4_v2a*.py'):
        files.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'tests').glob(pattern))
    manifest={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(files)}
    (package/'parent_sources.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n',encoding='utf-8',newline='\n')
    rm=(ROOT/'RM.md').read_bytes()
    (package/'rm_before.json').write_text(json.dumps(dict(bytes=len(rm),sha256=hashlib.sha256(rm).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(status='ISOLATED_SCAFFOLD_CREATED',protected_sources=len(manifest),training_code=record['training_code'])))


if __name__=='__main__':main()
