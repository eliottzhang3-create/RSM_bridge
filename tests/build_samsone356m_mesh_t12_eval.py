"""Create the isolated T1/T2 evaluator once; never rewrite an existing delivery."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT/'code/RSmol'
NAME = 'samsone356m_mesh_t12_eval'


def main():
    sys.path.insert(0, str(CODE))
    target = CODE/NAME
    if target.exists():
        raise SystemExit('Existing delivery is protected; edit explicitly instead of regenerating.')
    target.mkdir()
    source = CODE/'samsone356m_joint4_v2bc_eval'
    for name in ('__init__.py', 'arguments.py', 'benchmark.py', 'data.py', 'legacy_data.py',
                 'pro_data.py', 'pro_scoring.py', 'preflight.py', 'score.py', 'scoring.py', 'submit.py', 'run.sh'):
        value = (source/name).read_text(encoding='utf-8').replace(source.name, NAME)
        value = value.replace('356m-j4bc-', '356m-t12-')
        (target/name).write_text(value, encoding='utf-8', newline='\n')
    wrapper = CODE/f'run_{NAME}_3090.sh'
    wrapper.write_text((CODE/'run_samsone356m_joint4_v2bc_eval_3090.sh').read_text(encoding='utf-8')
                       .replace(source.name, NAME), encoding='utf-8', newline='\n')
    specs = {}
    for key, package, run in (
        ('t2_loop2_lora_r8', 'samsone356m_mesh_l14_28x2_t2_loop2_lora_r8', 'formal_20261225_170828910856176'),
        ('t1_whisper_last1', 'samsone356m_mesh_l14_28x2_t1_whisper_last1', 'formal_20261225_170217153899744')):
        producer = importlib.import_module(package+'.contract')
        specs[key] = dict(package=package, run=run, route=producer.ROUTE, schema=producer.SCHEMA,
                          stage=producer.STAGE, recipe=producer.RECIPE, geometry=producer.geometry(272824),
                          training_code=producer.code_identity(), scheduler=dict(completed_updates=4264,
                          next_lrs=producer.lrs_at(4264, producer.geometry(272824))))
    (target/'contracts.json').write_text(json.dumps(specs, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    old = (ROOT/'RM.md').read_bytes()
    (target/'rm_before.json').write_text(json.dumps(dict(bytes=len(old), sha256=hashlib.sha256(old).hexdigest()), indent=2)+'\n',
                                       encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
