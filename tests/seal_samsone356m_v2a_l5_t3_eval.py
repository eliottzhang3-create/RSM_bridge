"""One-time dependency snapshot; original manifests are never rewritten."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT/'code/RSmol'
PACKAGE = CODE/'samsone356m_v2a_l5_t3_eval'


def main():
    path = PACKAGE/'parent_sources.json'
    if path.exists():
        raise SystemExit('Dependency snapshot already exists; refusing to refresh it.')
    queue = [PACKAGE.name, 'samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8', 'samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214',
             'samsone356m_mesh_l14_28x2_acoustic_repool_qo_joint4','samsone_spri_stage1_manifest_merge', 'samsone_spri_stage1_manifest_filter',
             'samsone_spri_stage1_data_prepare', 'samsone_s2_data_prepare', 'mizar_s3_data_prepare']
    seen, files = set(), set()
    while queue:
        name = queue.pop()
        if name in seen: continue
        seen.add(name)
        package = CODE/name
        paths = list(package.rglob('*')) if package.is_dir() else [CODE/(name+'.py')]
        for source in paths:
            if not source.is_file() or source.suffix not in ('.py', '.json', '.sh', '.txt', '.yaml', '.yml'):
                continue
            if '__pycache__' in source.parts: continue
            if name != PACKAGE.name: files.add(source)
            if source.suffix == '.py':
                tree = ast.parse(source.read_text(encoding='utf-8-sig'))
                for node in ast.walk(tree):
                    modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else []
                    for module in modules:
                        top = module.split('.')[0]
                        if (CODE/top).is_dir() or (CODE/(top+'.py')).is_file(): queue.append(top)
    for name in ('samsone356m_mesh_l14_28x2_t3_repool_v2b_loop2_lora_r8', 'samsone356m_mesh_l5_28x2_acoustic_repool_qo_v2a_init214', 'samsone356m_joint4_v2a_init214_eval', 'samsone356m_mesh_permute_acoustic_eval'):
        files.add(CODE/f'run_{name}_3090.sh')
    for name in ('samsone356m_joint4_v2a_init214_eval', 'samsone356m_mesh_permute_acoustic_eval'):
        files.update(p for p in (CODE/name).glob('*') if p.suffix in ('.py', '.json', '.sh'))
    files.add(CODE/'scripts/audit_mizar_s1_raw_audio.py')
    value = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in sorted(files)}
    path.write_text(json.dumps(dict(files=value), ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    seal_readers()
    print(json.dumps(dict(protected_sources=len(value), packages=len(seen))))


def seal_readers():
    """Separate one-time snapshot for dataset.helpers dynamic imports."""
    path = PACKAGE/'reader_sources.json'
    if path.exists(): raise SystemExit('Reader snapshot already exists; refusing to refresh it.')
    files = {}
    for name in ('evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py', 'evaluate_mmar_5_10x2_5_mesh_mellow.py'):
        source = CODE/'scripts'/name
        files[source.relative_to(ROOT).as_posix()] = hashlib.sha256(source.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    path.write_text(json.dumps(dict(files=files), indent=2)+'\n', encoding='utf-8', newline='\n')


if __name__ == '__main__': main()
