"""One-time isolated evaluator scaffold; never overwrite existing packages."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
CODE=ROOT/'code/RSmol'
NAME='samsone356m_e3e4_eval'
PARENT='samsone356m_resume_bodylast_eval'


def main():
    package=CODE/NAME
    if package.exists():raise ValueError('destination already exists')
    package.mkdir()
    for path in (CODE/PARENT).iterdir():
        if path.suffix in ('.py','.sh'):
            (package/path.name).write_text(path.read_text(encoding='utf-8').replace(PARENT,NAME).replace('_resume_bodylast_eval_model','_e3e4_eval_model'),encoding='utf-8',newline='\n')
    wrapper=CODE/f'run_{NAME}_3090.sh'
    wrapper.write_text((CODE/f'run_{PARENT}_3090.sh').read_text(encoding='utf-8').replace(PARENT,NAME),encoding='utf-8',newline='\n')
    sys.path.insert(0,str(CODE))
    definitions={
        'baseline_e3e4':('samsone356m_mesh_l14_28x2_e3e4_baseline','formal_20261224_005544997685575','baseline'),
        'acoustic_e3e4':('samsone356m_mesh_l14_28x2_acoustic_loop2_lora4','formal_20261223_234153122706875','acoustic'),
        'repool_qo_e3e4':('samsone356m_mesh_l14_28x2_acoustic_repool_qo','formal_20261224_005556463771862','repool'),
    }
    contracts={}
    for key,(producer,run,mode) in definitions.items():
        module=importlib.import_module(producer+'.contract')
        contracts[key]=dict(package=producer,run=run,mode=mode,schema=module.SCHEMA,stage=module.STAGE,
            route=module.ROUTE,recipe=module.RECIPE,geometry=module.geometry(272824),
            provenance_checkpoint=module.DEFAULT_CHECKPOINT)
    (package/'contracts.json').write_text(json.dumps(contracts,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    (package/'source_contract_495.json').write_bytes((CODE/definitions['baseline_e3e4'][0]/'source_contract_495.json').read_bytes())
    files=set(json.loads((CODE/PARENT/'parent_sources.json').read_text(encoding='utf-8'))['files'])
    files.update(p.relative_to(ROOT).as_posix() for p in (CODE/PARENT).glob('*.py'))
    files.update([f'code/RSmol/{PARENT}/run.sh',f'code/RSmol/run_{PARENT}_3090.sh'])
    for producer,_,_ in definitions.values():
        files.update(p.relative_to(ROOT).as_posix() for p in (CODE/producer).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.json','.txt','.sh')
            and p.name not in ('sync_files.txt','parent_sources.json','rm_before.json'))
        files.add(f'code/RSmol/run_{producer}_3090.sh')
    manifest={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in sorted(files)}
    (package/'parent_sources.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n',encoding='utf-8',newline='\n')
    rm=(ROOT/'RM.md').read_bytes()
    (package/'rm_before.json').write_text(json.dumps(dict(bytes=len(rm),sha256=hashlib.sha256(rm).hexdigest()),indent=2)+'\n',encoding='utf-8',newline='\n')
    # All-option queries belong to501, never body-last498.
    for name in ('query.py','acoustic.py'):
        value=(CODE/'samsone356m_mesh_permute_acoustic_eval'/name).read_text(encoding='utf-8')
        value=value.replace('samsone356m_mesh_l14_28x2_acoustic_qnorm','samsone356m_mesh_l14_28x2_acoustic_loop2_lora4')
        (package/name).write_text(value,encoding='utf-8',newline='\n')
    print(json.dumps(dict(status='SCAFFOLD_CREATED',protected=len(manifest))))


if __name__=='__main__':main()
