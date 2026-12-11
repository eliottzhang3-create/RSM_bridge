"""Standard-library durable files, stable JSON identities, and process locks."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=True,
                               separators=(',', ':'), allow_nan=False).encode())


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate serialized JSON key: ' + key)
        result[key] = value
    return result


def stable(value):
    return json.loads(json.dumps(value, allow_nan=False), object_pairs_hook=unique_pairs)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=unique_pairs)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def sync_directory(path):
    if os.name != 'nt':
        descriptor = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    sync_directory(path.parent)


def sealed(value):
    value = stable(value)
    return dict(value, seal_sha256=digest(value))


def verify_seal(value):
    if value.get('seal_sha256') != digest({k: v for k, v in value.items() if k != 'seal_sha256'}):
        raise ValueError('invalid JSON seal')
    return value


def canonical_path(path):
    value = str(Path(path).expanduser().resolve())
    alias = '/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
    if value == alias or value.startswith(alias + '/'):
        value = '/hpc_stor03/sjtu_home/jinwei.zhang' + value[len(alias):]
    return value


def append(path, value):
    with Path(path).open('ab') as stream:
        stream.write((json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n').encode())
        stream.flush()
        os.fsync(stream.fileno())


def lines(path, repair=False):
    path = Path(path)
    if not path.exists():
        return []
    result, offset = [], 0
    with path.open('r+b' if repair else 'rb') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                if not repair:
                    raise ValueError('incomplete journal tail: ' + str(path))
                backup = path.with_name(path.name + f'.partial-{time.time_ns()}.bin')
                with backup.open('wb') as saved:
                    saved.write(line); saved.flush(); os.fsync(saved.fileno())
                stream.truncate(offset); stream.flush(); os.fsync(stream.fileno())
                break
            value = json.loads(line, object_pairs_hook=unique_pairs)
            if not isinstance(value, dict):
                raise ValueError('journal row must be an object')
            result.append(value)
            offset += len(line)
    return result


@contextmanager
def lock(folder, name='.lock'):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            if stream.tell() == 0:
                stream.write(b'0'); stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == 'nt':
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def claim(folder, binding):
    path = Path(folder) / 'run_config.json'
    if path.exists():
        if read(path) != stable(binding):
            raise ValueError('output belongs to different model/data/code/protocol')
    else:
        unexpected = [p.name for p in Path(folder).iterdir() if p.name not in ('.lock',)]
        if unexpected:
            raise ValueError('unowned nonempty output directory: ' + str(unexpected))
        write(path, binding)
