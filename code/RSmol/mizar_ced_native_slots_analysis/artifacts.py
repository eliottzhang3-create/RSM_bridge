"""Durable per-question arrays, relative identities and recoverable journal."""
import hashlib
import os
from pathlib import Path
from mizar_ced_loop_exit_analysis import storage


def filename(record):
    return f'arrays/{record["benchmark"]}/{record["row_index"]:04d}_{hashlib.sha256(record["key"].encode()).hexdigest()[:12]}.npz'


def write(directory, record, arrays):
    import numpy as np
    relative = filename(record)
    path = Path(directory)/relative
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.tmp.{os.getpid()}')
    metadata = {'key': record['key'], 'metadata_input_sha256': record['metadata_input_sha256'],
                'comparison_input_sha256': record['comparison_input_sha256']}
    values = {**arrays, 'question_identity_utf8': np.frombuffer(storage.digest(metadata).encode(), dtype=np.uint8)}
    for name, value in values.items():
        if not isinstance(value, np.ndarray) or value.dtype.hasobject:
            raise ValueError(f'object/nonarray payload refused: {name}')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **values)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return {'relative_path': relative, 'bytes': path.stat().st_size, 'sha256': storage.file_sha(path),
            'arrays': {name: {'shape': list(value.shape), 'dtype': str(value.dtype)} for name, value in values.items()},
            'question_identity_sha256': storage.digest(metadata)}


def verify(directory, row, inspect=False):
    item = row['array_artifact']
    metadata = {key: row[key] for key in ('key', 'metadata_input_sha256', 'comparison_input_sha256')}
    if storage.digest(metadata) != item['question_identity_sha256']:
        raise ValueError('array artifact belongs to a different question/input')
    relative = Path(item['relative_path'])
    root = Path(directory).resolve()
    path = root/relative
    if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(root):
        raise ValueError('array artifact path escapes result directory')
    if path.stat().st_size != item['bytes'] or storage.file_sha(path) != item['sha256']:
        raise ValueError(f'array artifact corrupt/missing: {path}')
    if inspect:
        import numpy as np
        with np.load(path, allow_pickle=False) as values:
            if set(values.files) != set(item['arrays']):
                raise ValueError('artifact array inventory differs')
            for name, expected in item['arrays'].items():
                value = values[name]
                if list(value.shape) != expected['shape'] or str(value.dtype) != expected['dtype']:
                    raise ValueError('artifact array shape/dtype differs')
            if values['question_identity_utf8'].tobytes().decode() != item['question_identity_sha256']:
                raise ValueError('artifact question binding differs')


def protected_sources():
    from . import config
    wanted = storage.read_json(config.PACKAGE/'parent_sources.json')
    import hashlib
    for relative, expected in wanted.items():
        path = config.ROOT/relative
        if hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected:
            raise ValueError(f'parent implementation changed: {relative}')
    return wanted
