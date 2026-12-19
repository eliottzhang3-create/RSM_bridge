from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'code/RSmol/samsone356m_nonloop_baseline_stage2'
entries=set()
for name in ('samsone356m_mesh_l14_28x2_stage2','samsone356m_nonloop_baseline'):
    entries.update((ROOT/'code/RSmol'/name/'sync_files.txt').read_text(encoding='utf-8').splitlines())
entries={n for n in entries if n and n!='RM.md' and not n.startswith('audit_reports/')}
entries.update(p.relative_to(ROOT).as_posix() for p in PACKAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
entries.update(['code/RSmol/run_samsone356m_nonloop_baseline_stage2_3090.sh','tests/test_samsone356m_nonloop_stage2.py',
    'tests/samsone356m_nonloop_stage2_cpu_worker.py','tests/validate_samsone356m_nonloop_stage2.py',
    'code/RSmol/samsone356m_nonloop_baseline_stage2/sync_files.txt'])
(PACKAGE/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
for p in [*PACKAGE.glob('*.py'),*(ROOT/'tests'/n for n in ('test_samsone356m_nonloop_stage2.py','samsone356m_nonloop_stage2_cpu_worker.py','validate_samsone356m_nonloop_stage2.py'))]:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
print('Python3.10 AST passed; sync paths',len(entries))
