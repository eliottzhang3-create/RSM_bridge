from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'code/RSmol'
P=BASE/'samsone356m_logitnorm_multistep_eval'
P.mkdir(exist_ok=False)
def write(name,value):
    (P/name).write_text(value,encoding='utf8',newline='\n')
parents={}
for folder in ('samsone356m_logitnorm_eval','samsone356m_dual_delta_eval','samsone356m_adqa_eval',
               'samsone356m_s2_multipass_option_logitnorm','samsone_stage1','samsone_eval','samsone356m_eval'):
    for file in (BASE/folder).rglob('*'):
        if file.is_file() and file.suffix in ('.py','.json','.sh','.txt','.md') and '__pycache__' not in file.parts:
            parents[file.relative_to(ROOT).as_posix()]=hashlib.sha256(file.read_bytes()).hexdigest()
write('parent_sources.json',json.dumps(dict(sources_raw_sha256=parents),indent=2)+'\n')
raw=(ROOT/'RM.md').read_bytes()
write('rm_before.json',json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),indent=2)+'\n')
mother=BASE/'samsone356m_dual_delta_eval'
for name in ('data.py','score.py','run.sh'):
    write(name,(mother/name).read_text().replace('samsone356m_dual_delta_eval','samsone356m_logitnorm_multistep_eval'))
write('preflight.py',(BASE/'samsone356m_logitnorm_eval/preflight.py').read_text())
write('recurrent.py',(BASE/'samsone356m_logitnorm_eval/recurrent.py').read_text())
s=(BASE/'samsone356m_logitnorm_eval/runtime.py').read_text()
s=s.replace('def checkpoint_contract(saved, model):','def checkpoint_contract(saved, model, step=12789):')
s=s.replace("    c = saved.get('contract', {})","    if step not in registry.STEPS:\n        raise ValueError('unregistered checkpoint step')\n    c = saved.get('contract', {})",1)
s=s.replace("saved['total_step'] != registry.STEP","saved['total_step'] != step")
s=s.replace("saved.get('cursor') != [3, 0]", "saved.get('cursor') != list(training.cursor(step, expected_geometry))\n            or saved.get('cursor') != list(registry.STEPS[step]['cursor'])")
s=s.replace("expected_geometry['total_steps'] != registry.STEP", "expected_geometry['total_steps'] != registry.TOTAL_STEPS\n            or step not in expected_geometry['checkpoint_steps']")
s=s.replace("raise ValueError('expected formal schema101 LogitNorm route/step12789/cursor[3,0]/FP32 recipe and actual-row geometry')", "raise ValueError(f'expected formal schema101 LogitNorm route/step{step}/cursor{registry.STEPS[step][\"cursor\"]}/3epoch FP32 recipe and actual-row geometry')")
s=s.replace('checkpoint_contract(saved, args.model)','checkpoint_contract(saved, args.model, args.step)')
s=s.replace("execution=dict(model=args.model, schedule=list(schedule)", "execution=dict(model=args.model, checkpoint_step=args.step, schedule=list(schedule)")
s=s.replace('    from .data import AdmissionError','    from samsone356m_adqa_eval.data import AdmissionError')
write('runtime.py',s)
s=(mother/'benchmark.py').read_text()
s=s.replace(", question=sample['question']",'')
s=s.replace('value = dict(benchmark=a.benchmark, model=registry.KEY,', 'value = dict(benchmark=a.benchmark, model=registry.KEY, checkpoint_step=a.step,')
s=s.replace("report = dict(status='FAILED', benchmark=a.benchmark, model=registry.KEY,", "report = dict(status='FAILED', benchmark=a.benchmark, model=registry.KEY, checkpoint_step=a.step,")
s=s.replace("        phase = 'scoring'", "        report['empty_answers'] = sum(not r['generation']['generated_text'] for r in journal.rows)\n        phase = 'scoring'")
write('benchmark.py',s)
s=(BASE/'samsone356m_logitnorm_eval/arguments.py').read_text()
s=s.replace('from samsone356m_eval import arguments as native','from samsone356m_eval import arguments as native\nfrom samsone356m_adqa_eval import arguments as adqa')
s=s.replace('return native.protocol(dtype)',"return adqa.protocol(dtype) if benchmark == 'adqa' else native.protocol(dtype)")
s=s.replace('checkpoint=registry.checkpoint()','checkpoint=None')
s=s.replace("choices=('all', *registry.ROWS)","choices=('all', *registry.TARGETS)")
s=s.replace("        p.add_argument('--benchmark', choices=tuple(registry.ROWS), required=True)","        p.add_argument('--benchmark', choices=tuple(registry.ROWS), required=True)\n        p.add_argument('--step', type=int, choices=tuple(registry.STEPS), required=True)")
s=s.replace('    a.model = registry.KEY', '''    a.model = registry.KEY
    if (a.step, a.benchmark) not in registry.TARGETS.values():
        raise ValueError('this delivery contains only step12789 ADQA and step8526 MMAU/MMAR/ADQA')
    a.checkpoint = a.checkpoint or registry.checkpoint(a.step)''')
s=s.replace('registry.output(a.benchmark, a.output_root)','registry.output(a.step, a.benchmark, a.output_root)')
s=s.replace('    from samsone_eval.arguments import resolve as resolve_data\n    resolve_data(a)', '''    if a.benchmark == 'adqa':
        a.dataset_dir = a.dataset_dir or common.REMOTE/'data/ADQA'
        a.metadata_json = a.metadata_json or a.dataset_dir/'eval.jsonl'
        if a.parquet is not None or a.audio_root is not None or a.evaluation_script is not None:
            raise ValueError('ADQA uses dataset-relative audio_path and existing v3 local scorer')
    else:
        from samsone_eval.arguments import resolve as resolve_data
        resolve_data(a)''')
s=s.replace("values = ['--benchmark', a.benchmark, '--dtype', 'float32']", "values = ['--step', str(a.step), '--benchmark', a.benchmark, '--dtype', 'float32']")
s=s.replace('samsone356m_logitnorm_eval','samsone356m_logitnorm_multistep_eval')
s=s.replace("    paths += [common.ROOT/'samsone356m_s2_eval/comparison.py']", "    paths += list((common.ROOT/'samsone356m_adqa_eval').glob('*.py'))\n    paths += [common.ROOT/'samsone356m_s2_eval/comparison.py']")
write('arguments.py',s)
write('__init__.py','"""Four isolated schema101 LogitNorm checkpoint evaluations; original protocols."""\n')
(BASE/'run_samsone356m_logitnorm_multistep_eval_3090.sh').write_text(
    (BASE/'run_samsone356m_logitnorm_eval_3090.sh').read_text().replace('samsone356m_logitnorm_eval','samsone356m_logitnorm_multistep_eval'),encoding='utf8',newline='\n')
print('Created isolated package; protected existing files:',len(parents))
