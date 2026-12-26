"""One-time isolated delivery construction; existing outputs cannot be regenerated."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT/'code/RSmol'
NAME = 'samsone356m_v2a_l5_t3_eval'


def main():
    sys.path.insert(0, str(CODE))
    package = CODE/NAME
    if package.exists(): raise SystemExit('Refusing to regenerate an existing delivery')
    package.mkdir()
    plain, branch = 'samsone356m_mesh_t12_eval', 'samsone356m_joint4_v2a_init214_eval'
    for parent, names in ((plain, ('__init__.py', 'arguments.py', 'benchmark.py', 'data.py', 'legacy_data.py',
        'pro_data.py', 'pro_scoring.py', 'preflight.py', 'score.py', 'scoring.py', 'submit.py', 'summarize.py', 'run.sh')),
        (branch, ('runtime.py', 'repool.py', 'repool_query.py', 'query.py', 'storage.py'))):
        for name in names:
            text = (CODE/parent/name).read_text(encoding='utf-8').replace(parent, NAME)
            text = text.replace('_mesh_t12_eval_model', '_v2a_l5_t3_eval_model').replace('_joint4_v2a_init214_eval_model', '_v2a_l5_t3_eval_model')
            text = text.replace('356m-t12-', '356m-l5t3-')
            (package/name).write_text(text, encoding='utf-8', newline='\n')
    (CODE/f'run_{NAME}_3090.sh').write_text((CODE/f'run_{plain}_3090.sh').read_text(encoding='utf-8').replace(plain, NAME), encoding='utf-8', newline='\n')
    specs = {}
    for key, source, run in (
        ('l5_28_v2a_prep214', 'samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214', 'formal_20261225_170326608598490'),
        ('t3_v2a_loop2_lora_r8', 'samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8', 'formal_20261225_170351914170810')):
        c = importlib.import_module(source+'.contract')
        specs[key] = dict(package=source, run=run, route=c.ROUTE, schema=c.SCHEMA, stage=c.STAGE,
            recipe=c.RECIPE, geometry=c.geometry(272824), training_code=c.code_identity(),
            scheduler=dict(completed_updates=4264, next_lrs=c.lrs_at(4264, c.geometry(272824))),
            initial_checkpoint=c.DEFAULT_CHECKPOINT)
    (package/'contracts.json').write_text(json.dumps(specs, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    source = CODE/specs['t3_v2a_loop2_lora_r8']['package']/'source_contract_504_step214.json'
    (package/source.name).write_bytes(source.read_bytes())
    old = (ROOT/'RM.md').read_bytes()
    (package/'rm_before.json').write_text(json.dumps(dict(bytes=len(old), sha256=hashlib.sha256(old).hexdigest()), indent=2)+'\n', encoding='utf-8', newline='\n')


if __name__ == '__main__': main()
