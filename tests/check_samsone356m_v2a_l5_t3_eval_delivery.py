"""Standard-library final gate for exact targets, current CPU evidence and deployable files."""
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code/RSmol'))
from samsone356m_v2a_l5_t3_eval import arguments, registry, submit
NAME = registry.PACKAGE.name


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protected = arguments.verify_parents()
    evidence = json.loads((ROOT/f'audit_reports/{NAME}_validation.json').read_text(encoding='utf-8'))
    latest = evidence['latest']
    assert latest['status'] == 'PASS_LOCAL_CPU' and latest['tests'] == 22 and latest['skipped'] == 0
    assert latest['selected_tests'] == ['test_'+NAME]
    assert latest['source_identity'] == arguments.source_identity()
    assert all(sha(ROOT/n) == value for n, value in latest['source_raw_sha256'].items())
    prior = json.loads((registry.PACKAGE/'rm_before.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/'RM.md').read_bytes()[-prior['bytes']:]).hexdigest() == prior['sha256']
    expected = {
        'l5_28_v2a_prep214': (521, 'MESH_REPOOL_V2A_L5_28_PREP214_TWO_EPOCHS', 'formal_20261225_170326608598490', 56, 4, 1493995, 11),
        't3_v2a_loop2_lora_r8': (511, 'MESH_T3_V2A_INIT504_STEP214_TWO_EPOCHS', 'formal_20261225_170351914170810', 47, 13, 3529195, 12),
    }
    assert list(registry.MODELS) == list(expected)
    readme = (registry.PACKAGE/'README.md').read_text(encoding='utf-8')
    models = {}
    branch_hashes = []
    for key, spec in registry.MODELS.items():
        schema, stage, run, logical, start, added, groups = expected[key]
        assert (spec['schema'], spec['stage'], spec['run'], len(spec['schedule']), spec['core'][0], spec['added_parameters']) == (schema, stage, run, logical, start, added)
        c = importlib.import_module(spec['package']+'.contract')
        snapshot = registry.CONTRACTS[key]
        assert c.RECIPE == snapshot['recipe'] and c.code_identity() == snapshot['training_code']
        assert c.geometry(272824) == snapshot['geometry'] and len(c.PEAKS) == groups
        assert snapshot['scheduler'] == dict(completed_updates=4264, next_lrs=c.lrs_at(4264, snapshot['geometry']))
        assert snapshot['initial_checkpoint'] == c.DEFAULT_CHECKPOINT
        assert spec['schedule'] == tuple(range(start))+tuple(range(start, 28))*2+tuple(range(28, 32))
        assert spec['slots'] == 5 and spec['routers'] == registry.ROUTERS and spec['repool']['parameters'] == 1465165
        branch_hashes.append(hashlib.sha256((c.PACKAGE/'repool.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest())
        if key == registry.L5:
            assert c.SCHEMA == 521 and c.PREPARE_STEPS == 214 and spec['lora'] is False
            assert snapshot['geometry']['text_epochs'] == [1, 2]
        else:
            assert c.SOURCE_CONTRACT == registry.SOURCE and c.SOURCE_CONTRACT['schema'] == 504
            assert c.RECIPE['source_model_contract_sha256'] == c.digest(registry.SOURCE)
            assert spec['lora']['rank'] == 8 and spec['lora']['scaling'] == 2. and spec['lora']['enabled_loop'] == 1
            assert spec['lora']['parameters'] == 2035200
        exact = '/hpc_stor03/sjtu_home/jinwei.zhang/outputs/RSmol/'+spec['route']+'/'+run+'/formal/checkpoints/model--step-4264.ckpt'
        assert exact in readme and str(registry.checkpoint(key)).replace(chr(92), '/').endswith(exact)
        models[key] = dict(checkpoint=exact, schema=schema, core=list(spec['core']), logical_layers=logical, training_code=c.code_identity(),
            initial_checkpoint=snapshot['initial_checkpoint'], named_groups=groups, added_parameters=added, **registry.training_fields(key),
            outputs={task: str(registry.output(key, task)).replace(chr(92), '/') for task in registry.ROWS})
    assert len(set(branch_hashes)) == 1
    jobs = submit.planned(submit.parse_args(['all', '--check-args']))
    assert len(jobs) == 8 and len({j.output_dir for j in jobs}) == 8 and len({j.checkpoint for j in jobs}) == 2
    for job in jobs:
        assert job.model+'-'+job.benchmark in readme
        cmd = submit.command(job, 'delivery')
        assert cmd[cmd.index('-p')+1] == 'pdgpu-3090' and cmd[cmd.index('-g')+1] == '1'
        assert job.initial_checkpoint == registry.initial(job.model).absolute()
        assert (job.preparation_checkpoint is not None) == (job.model == registry.L5)
    files = [p for p in registry.PACKAGE.iterdir() if p.is_file()]
    files += [ROOT/'code/RSmol'/f'run_{NAME}_3090.sh', *ROOT.glob(f'tests/*{NAME}*.py'), ROOT/f'audit_reports/{NAME}_validation.json']
    for path in files:
        value = path.read_text(encoding='utf-8')
        if path.suffix == '.py': ast.parse(value, feature_version=(3, 10))
        assert all(line == line.rstrip() for line in value.splitlines()), path
        assert value.endswith('\n') and not value.endswith('\n\n'), path
    sync = (registry.PACKAGE/'sync_files.txt').read_text(encoding='utf-8').splitlines()
    assert len(sync) == len(set(sync)) and all((ROOT/n).is_file() for n in sync)
    assert all(p.relative_to(ROOT).as_posix() in sync for p in files)
    assert not any('__pycache__' in n or '.hrm_test_runtime' in n or n.endswith(('.ckpt', '.wav', '.parquet', '.zip')) for n in sync)
    ignored = subprocess.run(['git', 'check-ignore', '--stdin'], input='\n'.join(sync)+'\n', text=True, capture_output=True, cwd=ROOT)
    assert ignored.returncode == 1, (ignored.returncode, ignored.stdout, ignored.stderr)
    bash = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else 'bash'
    for path in (registry.PACKAGE/'run.sh', ROOT/'code/RSmol'/f'run_{NAME}_3090.sh'):
        subprocess.run([bash, '-n', str(path)], check=True)
    for block in re.findall(r'```bash\n(.*?)```', readme, re.S):
        subprocess.run([bash, '-n'], input=block, text=True, check=True)
    subprocess.run(['git', 'diff', '--check', '--', 'RM.md', f'code/RSmol/{NAME}', f'code/RSmol/run_{NAME}_3090.sh'], check=True, cwd=ROOT)
    report = dict(status='PASS_LOCAL_DELIVERY', evaluation_tasks=8, generation_rows_per_checkpoint=9592, total_generation_rows=19184,
        models=models, local_cpu_tests=22, zero_skips=True, source_identity=arguments.source_identity(), protected_sources=protected,
        rm_original_bytes_preserved=True, sync_paths=len(sync),
        production=dict(checkpoints='REMOTE_ONLY_NOT_READ', full_audio='REMOTE_ONLY_NOT_READ', cuda='NOT_RUN', vc='NOT_SUBMITTED'))
    (ROOT/f'audit_reports/{NAME}_delivery.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps(dict(status=report['status'], tasks=8, tests=22, sync_paths=len(sync), protected_sources=protected)))


if __name__ == '__main__': main()
