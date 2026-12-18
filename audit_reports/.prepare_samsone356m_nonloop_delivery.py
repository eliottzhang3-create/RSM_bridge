from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parents[1]
test=ROOT/'tests/test_samsone356m_nonloop.py'
text=test.read_text()
start=text.index('    def setUp(self):')
text=text[:start]+'\n'.join(line[4:] if line.startswith('        ') else line for line in text[start:].splitlines())+'\n'
text=text.replace('Real native32 MeSH math, labels, gradients, full data and DDP recovery.','Original native32 baseline, matched MeSH controls, full data and DDP recovery.')
text=text.replace('test_microbatch_mean_objective_and_three_curves_not_global_token_ce','test_microbatch_mean_objective_and_two_curves_not_global_token_ce')
ast.parse(text,feature_version=(3,10))
test.write_text(text,encoding='utf-8',newline='\n')
package=ROOT/'code/RSmol/samsone356m_nonloop_baseline'
entries=set((ROOT/'code/RSmol/samsone356m_mesh_l14_28x2/sync_files.txt').read_text().splitlines())
entries={n for n in entries if n and n!='RM.md' and not n.startswith('audit_reports/')}
entries.update(p.relative_to(ROOT).as_posix() for p in package.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
entries.update(['code/RSmol/run_samsone356m_nonloop_baseline_3090.sh','tests/test_samsone356m_nonloop.py',
    'tests/samsone356m_nonloop_cpu_worker.py','tests/validate_samsone356m_nonloop.py',
    'code/RSmol/samsone356m_nonloop_baseline/sync_files.txt'])
(package/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
for p in [*package.glob('*.py'),test,ROOT/'tests/samsone356m_nonloop_cpu_worker.py',ROOT/'tests/validate_samsone356m_nonloop.py']:
    ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,10))
print('Python3.10 AST passed; sync entries',len(entries))
