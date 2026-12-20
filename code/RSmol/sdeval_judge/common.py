"""Strict JSON, content identities and durable storage; no model dependencies."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def bytes_sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('duplicate JSON key: '+k)
            result[k] = v
        return result
    return json.loads(data, object_pairs_hook=pairs,
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid JSON number: '+x)))


def read(path):
    return decode(Path(path).read_bytes())


def identity(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda: stream.read(1024*1024), b''):
            h.update(b)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('input changed while hashing: '+str(path))
    return dict(bytes=after.st_size, sha256=h.hexdigest())


def replace(source, target):
    for attempt in range(21):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != 'nt' or attempt == 20:
                raise
            time.sleep(.025)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.{os.getpid()}.partial')
    with temp.open('wb') as f:
        f.write(canonical(value)+b'\n'); f.flush(); os.fsync(f.fileno())
    replace(temp, path)


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                f.write(b'0'); f.flush()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                raise RuntimeError('another judge process owns '+str(path)) from e
        else:
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise RuntimeError('another judge process owns '+str(path)) from e
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def append(path, binding, event):
    value = dict(binding_sha256=binding, event=event)
    value['checksum'] = sha(value)
    with Path(path).open('ab') as f:
        f.write(canonical(value)+b'\n'); f.flush(); os.fsync(f.fileno())


def journal(path, binding, *, repair=False):
    """Only our judge journal may be repaired. Generation inputs are read-only."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes(); result = []; valid = 0
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b'\n'):
            if not repair:
                raise ValueError('incomplete judge journal tail; use pilot/judge to back up and recover it')
            backup = path.with_name(path.name+f'.before-repair-{time.time_ns()}.bak')
            with backup.open('xb') as f:
                f.write(raw); f.flush(); os.fsync(f.fileno())
            with path.open('r+b') as f:
                f.truncate(valid); f.flush(); os.fsync(f.fileno())
            break
        value = decode(line)
        if (not isinstance(value, dict) or set(value) != {'binding_sha256', 'event', 'checksum'}
                or value['binding_sha256'] != binding
                or value['checksum'] != sha({k: v for k, v in value.items() if k != 'checksum'})):
            raise ValueError('judge journal identity/checksum differs')
        result.append(value['event']); valid += len(line)
    return result
