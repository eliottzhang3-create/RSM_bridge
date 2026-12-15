"""Reproduce the bundled source-only snapshot from the three exact Git revisions.

Maintainer utility, not invoked on the server. No checkout/reset/network/model.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'code/RSmol/mizar_ced_loop_exit_analysis'
SNAPSHOT = PACKAGE/'training_snapshot'
FAMILY = 'code/RSmol/mellow_official_training_c8204d8_adamw_cosine/'
TARGETS = {
    'base': ('cf4ba26f60ae88002b50c489fc72a6da112ebe6e',
             'mizar_stage1_fixed20_gbs256_3epochs_ced_small'),
    'recursive': ('232fa624edc126d3f88a911ca13ccb7c71ebaeb6',
                  'mizar_stage1_fixed20_gbs256_3epochs_recursive_5_10_5_ced_small'),
    'mesh': ('b97cacfd81c12832aff4a56971b9fd9e6359e440',
             'mizar_stage1_fixed20_gbs256_3epochs_recursive_mesh_ced_small'),
}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def main():
    files, targets = {}, {}

    def copy(revision, name):
        value = git('show', revision+':'+name).replace(b'\r\n', b'\n')
        destination = SNAPSHOT/name
        if destination.exists() and destination.read_bytes() != value:
            raise ValueError(f'refusing to overwrite a differing source snapshot: {destination}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(value)
        files[name] = {'sha256': hashlib.sha256(value).hexdigest(), 'git_revision': revision,
                       'bytes_lf': len(value)}

    for name, (revision, directory) in TARGETS.items():
        relative = FAMILY+directory
        paths = git('ls-tree', '-r', '--name-only', revision, '--', relative).decode('utf-8').splitlines()
        if not paths:
            raise ValueError(f'missing historical route: {revision}:{relative}')
        for path in paths:
            copy(revision, path)
        root = SNAPSHOT/relative
        definition = importlib.util.spec_from_file_location('_snapshot_build_'+name, root/'contract.py')
        contract = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(contract)
        targets[name] = {'git_revision': revision, 'route_relative': relative,
                         'route_variant': contract.ROUTE, 'training_code_sha256': contract.code_digest(),
                         'training_source_files': len([p for p in paths if p.endswith(('.py', '.sh'))])}
    # These two shared implementations are byte-identical in all three revisions.
    for basename in ('recursive_model_5_10_5.py', 'recursive_model_5_10x2_5_mesh.py'):
        name = 'code/RSmol/'+basename
        contents = [git('show', revision+':'+name).replace(b'\r\n', b'\n') for revision, _ in TARGETS.values()]
        if any(value != contents[0] for value in contents[1:]):
            raise ValueError('shared implementations differ between training revisions')
        if (ROOT/name).read_bytes().replace(b'\r\n', b'\n') != contents[0]:
            raise ValueError('current shared implementation differs from the pinned training source')
        copy(TARGETS['recursive'][0], name)
    manifest = {'schema': 'mizar_ced_loop_exit_bundled_training_sources_v1',
                'source': 'original Git objects, LF normalized, no semantic edits',
                'targets': targets, 'files': dict(sorted(files.items()))}
    (PACKAGE/'source_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({'files': len(files), 'bytes_lf': sum(v['bytes_lf'] for v in files.values()), 'targets': targets}, indent=2))


if __name__ == '__main__':
    main()
