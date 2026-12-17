from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
package=ROOT/'code/RSmol/samsone356m_mesh_l14_28x2'
entries=set()
for parent in ('samsone_spri_nonloop_baseline','samsone356m_s2_full_finetune'):
    entries.update((ROOT/'code/RSmol'/parent/'sync_files.txt').read_text().splitlines())
entries.update(p.relative_to(ROOT).as_posix() for p in package.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
entries.update(['code/RSmol/run_samsone356m_mesh_l14_28x2_3090.sh',
    'tests/test_samsone356m_mesh.py','tests/samsone356m_mesh_cpu_worker.py','tests/validate_samsone356m_mesh.py',
    'code/RSmol/samsone356m_mesh_l14_28x2/sync_files.txt'])
entries={n for n in entries if n and not n.startswith('audit_reports/') and n!='RM.md'}
(package/'sync_files.txt').write_text('\n'.join(sorted(entries))+'\n',encoding='utf-8',newline='\n')
print('sync entries',len(entries))
