"""Independent durable journals; reuse original proven atomic serialization only."""
from pathlib import Path
import json
import os
import time
from eureka_audio import common
from .atomic import (object_sha, seal, verify_seal, output_lock,
                                            claim, read_json, write_json, write_jsonl)
from .atomic import text_sha, file_sha


def read_rows(path):
    path = Path(path)
    if not path.exists(): return []
    rows, offset = [], 0
    with path.open('r+b') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                path.with_name(path.name+f'.partial-{time.time_ns()}.bin').write_bytes(line)
                stream.truncate(offset); stream.flush(); os.fsync(stream.fileno())
                break
            try:
                value = json.loads(line)
                verify_seal(value)
            except (ValueError, UnicodeError, AttributeError) as exc:
                raise ValueError(f'corrupt complete sealed record: {path} byte={offset}') from exc
            rows.append(value); offset += len(line)
    return rows


def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('ab') as stream:
        stream.write((json.dumps(seal(value), ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8'))
        stream.flush(); os.fsync(stream.fileno())


def tensor_write(path, value, meta):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+f'.tmp.{os.getpid()}')
    with temp.open('wb') as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    write_json(path.with_suffix('.json'), seal(dict(meta, file_sha256=common.file_sha(path))))


def tensor_read(path, expected):
    import torch
    meta = verify_seal(read_json(path.with_suffix('.json')))
    if any(meta.get(k) != v for k, v in expected.items()) or meta['file_sha256'] != common.file_sha(path):
        raise ValueError(f'boundary cache identity/content differs: {path}')
    return torch.load(path, map_location='cpu', weights_only=True), meta
