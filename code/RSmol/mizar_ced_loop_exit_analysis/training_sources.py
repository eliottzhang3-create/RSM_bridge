"""Verify bundled, exact historical training sources without Git or CUDA.

Historical route layout is retained so contract code_digest and shared-source
hashes keep their original meaning. The current shared decoders are identical
to the bundled originals; import those verified live modules first to preserve
the existing adapters' module-origin audits without editing those adapters.
"""
import hashlib
import importlib
from pathlib import Path, PurePosixPath
import sys

from . import config, storage

SNAPSHOT = config.PACKAGE/'training_snapshot'
MANIFEST = config.PACKAGE/'source_manifest.json'
SHARED = ('recursive_model_5_10_5', 'recursive_model_5_10x2_5_mesh')


def manifest():
    value = storage.read_json(MANIFEST)
    if value.get('schema') != 'mizar_ced_loop_exit_bundled_training_sources_v1' or set(value['targets']) != set(config.TARGETS):
        raise ValueError('unsupported bundled training source manifest')
    return value


def source_paths():
    return [SNAPSHOT/name for name in manifest()['files']]


def training_digest(root):
    result = hashlib.sha256()
    for path in sorted(Path(root).rglob('*')):
        if path.suffix in ('.py', '.sh') and '__pycache__' not in path.parts:
            result.update(path.relative_to(root).as_posix().encode('utf-8')+b'\0')
            result.update(path.read_bytes().replace(b'\r\n', b'\n'))
    return result.hexdigest()


def verify():
    value = manifest()
    for name, expected in value['files'].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('invalid relative bundled source path')
        path = SNAPSHOT/name
        if (not path.is_file() or path.is_symlink()
                or not path.resolve().is_relative_to(SNAPSHOT.resolve())
                or hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected['sha256']):
            raise ValueError(f'bundled training source differs or is missing: {path}')
    actual = {p.relative_to(SNAPSHOT).as_posix() for p in SNAPSHOT.rglob('*')
              if p.is_file() and '__pycache__' not in p.parts}
    if actual != set(value['files']):
        raise ValueError('bundled training snapshot has missing or extra files')
    for name, profile in value['targets'].items():
        observed = training_digest(SNAPSHOT/profile['route_relative'])
        if observed != profile['training_code_sha256']:
            raise ValueError(f'{name}: bundled route code_digest differs')
    for name in SHARED:
        expected = value['files']['code/RSmol/'+name+'.py']['sha256']
        current = config.ROOT/(name+'.py')
        if hashlib.sha256(current.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
            raise ValueError(f'current shared decoder differs from the trained implementation: {current}')
    return value


def validate_runtime(spec):
    value = verify()
    profile = value['targets'][spec['target']]
    runtime = storage.read_json(spec['runtime_config'])
    contract = runtime.get('contract', {})
    loaded = training_digest(spec['route_root'])
    wanted = profile['training_code_sha256']
    if (runtime.get('mode') != 'formal' or runtime.get('route') != profile['route_variant']
            or contract.get('route') != profile['route_variant']
            or runtime.get('contract_sha256') != storage.digest(contract)):
        raise ValueError('runtime.json has a different route or corrupt contract identity')
    if contract.get('code_sha256') != wanted or loaded != wanted:
        raise ValueError('training source identity mismatch: '+str({
            'target': spec['target'], 'git_revision': profile['git_revision'],
            'runtime_code_sha256': contract.get('code_sha256'),
            'loaded_code_sha256': loaded, 'bundled_code_sha256': wanted}))
    if spec['family'] != 'base':
        name = 'recursive_model_5_10x2_5_mesh' if spec['family'] == 'mesh' else 'recursive_model_5_10_5'
        path = spec['route_root'].resolve().parents[1]/(name+'.py')
        expected = value['files']['code/RSmol/'+name+'.py']['sha256']
        if (contract.get('recursive_model_source_sha256') != expected or not path.is_file()
                or hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected):
            raise ValueError('runtime or route-local shared decoder differs from trained source')
    return {'status': 'PASS', 'kind': 'bundled_exact_historical_training_sources',
            'git_revision': profile['git_revision'], 'training_code_sha256': wanted,
            'route_root': str(spec['route_root'])}


def activate():
    verify()
    sys.path.insert(0, str(config.ROOT))
    for name in SHARED:
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != (config.ROOT/(name+'.py')).resolve():
            raise ValueError('shared decoder import escaped the verified live source')
