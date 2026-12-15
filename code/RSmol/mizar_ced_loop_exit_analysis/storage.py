"""Atomic reports and checksummed, recoverable per-question journals."""
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            result.update(block)
    return result.hexdigest()


def file_identity(path):
    path = Path(path)
    before = path.stat()
    sha = file_sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'file changed while hashing: {path}')
    return {'path': str(path), 'bytes': after.st_size,
            'mtime_ns': after.st_mtime_ns, 'sha256': sha}


def verify_file(item, full=False):
    info = Path(item['path']).stat()
    if (info.st_size != item['bytes'] or info.st_mtime_ns != item['mtime_ns']
            or full and file_sha(item['path']) != item['sha256']):
        raise ValueError(f'input changed: {item["path"]}')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with tmp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


@contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.loop-exit.lock').open('a+b') as stream:
        if not stream.tell():
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f'output already in use: {directory}') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def claim(directory, identity):
    directory = Path(directory)
    path = directory / 'run_config.json'
    if path.is_file():
        if read_json(path) != identity:
            raise ValueError('output identity differs: checkpoint/data/code/protocol/environment')
    elif any(p.name != '.loop-exit.lock' for p in directory.iterdir()):
        raise FileExistsError(f'refusing nonempty unowned directory: {directory}')
    else:
        write_json(path, identity)


def sealed(value):
    return {**value, 'record_sha256': digest(value)}


def validate_record(value):
    if value.get('record_sha256') != digest({k: v for k, v in value.items() if k != 'record_sha256'}):
        raise ValueError('journal record checksum differs')
    return value


def append(path, value):
    with Path(path).open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(sealed(value), ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def journal(path, recover=False):
    path = Path(path)
    if not path.exists():
        return []
    result, offset = [], 0
    with path.open('r+b' if recover else 'rb') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                if not recover:
                    raise ValueError(f'incomplete journal tail: {path}')
                # Preserve exact evidence before removing an interrupted final write.
                backup = path.with_name(path.name + '.partial-' + hashlib.sha256(line).hexdigest()[:16])
                if backup.exists() and backup.read_bytes() != line:
                    raise ValueError('partial backup identity differs')
                if not backup.exists():
                    with backup.open('xb') as saved:
                        saved.write(line)
                        saved.flush()
                        os.fsync(saved.fileno())
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                result.append(validate_record(json.loads(line)))
            except (ValueError, UnicodeError, AttributeError) as exc:
                raise ValueError(f'corrupt complete journal line: {path} offset={offset}') from exc
            offset += len(line)
    return result
