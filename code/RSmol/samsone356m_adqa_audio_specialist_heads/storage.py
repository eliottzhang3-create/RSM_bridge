"""Exclusive output ownership and checksummed, resumable per-item observations."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import time
from samsone_stage1 import common
from . import config


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sealed(value):
    return dict(value, sha256=common.sha(value))


def verify(value):
    if value.get('sha256') != common.sha({k: v for k, v in value.items() if k != 'sha256'}):
        raise ValueError('content checksum mismatch')
    return value


@contextmanager
def lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.specialist.lock').open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def differences(expected, actual, path='$'):
    if type(expected) is not type(actual):
        return [dict(path=path, expected=expected, actual=actual)]
    if isinstance(expected, dict):
        result = []
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                result.append(dict(path=path+'.'+key, expected=expected.get(key), actual=actual.get(key)))
            else:
                result.extend(differences(expected[key], actual[key], path+'.'+key))
        return result
    if isinstance(expected, list):
        if len(expected) != len(actual):
            return [dict(path=path+'.length', expected=len(expected), actual=len(actual))]
        return [d for i, (e, a) in enumerate(zip(expected, actual))
                for d in differences(e, a, path+f'[{i}]')]
    return [] if expected == actual else [dict(path=path, expected=expected, actual=actual)]


def freeze(path, value):
    value = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        old = read(path)
        if old != value:
            diagnostic = path.with_name(path.name+f'.mismatch-{time.time_ns()}.json')
            common.write_json(diagnostic, dict(differences=differences(old, value)[:64], actual=value))
            raise ValueError(f'identity/content changed: {path}; differences saved: {diagnostic}')
    else:
        common.write_json(path, value)
    return value


def claim(directory, identity):
    target = directory/'run_config.json'
    if not target.exists() and any(p.name != '.specialist.lock' for p in directory.iterdir()):
        raise FileExistsError(f'nonempty unowned output: {directory}')
    return freeze(target, identity)


def recover(path):
    rows, offset = [], 0
    if not path.exists():
        return rows
    with path.open('r+b') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                backup = path.with_name(path.name+f'.partial-{time.time_ns()}.bin')
                with backup.open('wb') as out:
                    out.write(line); out.flush(); os.fsync(out.fileno())
                stream.truncate(offset); stream.flush(); os.fsync(stream.fileno())
                break
            try:
                rows.append(verify(json.loads(line)))
            except (ValueError, UnicodeError, AttributeError) as exc:
                raise ValueError(f'bad complete row at byte {offset}: {path}') from exc
            offset += len(line)
    return rows


def append(path, value):
    with path.open('ab') as stream:
        stream.write((json.dumps(value, allow_nan=False)+'\n').encode('utf-8'))
        stream.flush(); os.fsync(stream.fileno())


def validate_condition(value, record):
    mass = value['audio_mass']
    if (len(mass) != config.LAYERS or any(len(v) != config.HEADS for v in mass)
            or any(not math.isfinite(x) or not 0 <= x <= 1+1e-6 for layer in mass for x in layer)):
        raise ValueError('invalid 32x15 audio attention mass')
    logits = value['option_logits']
    if len(logits) != len(record['choices']):
        raise ValueError('option slots changed')
    valid = [i for i, enabled in enumerate(record['choice_valid_mask']) if enabled]
    if any((not isinstance(logits[i], (float, int)) or not math.isfinite(logits[i]))
           if i in valid else logits[i] is not None for i in range(len(logits))):
        raise ValueError('invalid option logits/empty slots')
    prediction = max(valid, key=lambda i: logits[i])
    if value['prediction'] != prediction or value['correct'] != int(prediction == record['gold_index']):
        raise ValueError('saved prediction/correctness differs')
    if value['prefix_length'] != record['readout']+1:
        raise ValueError('prefix/readout changed')


class Journal:
    def __init__(self, directory, manifest, identity):
        self.path = directory/'observations.jsonl'
        self.records = manifest['records']
        self.identity = common.sha(identity)
        self.rows = recover(self.path)
        if len(self.rows) > len(self.records):
            raise ValueError('extra observations')
        for i, row in enumerate(self.rows):
            self.validate(row, i)

    def validate(self, row, i):
        r = self.records[i]
        if (row['index'] != i or row['id'] != r['id'] or row['record_sha256'] != r['record_sha256']
                or row['run_sha256'] != self.identity):
            raise ValueError(f'observation identity/order mismatch at {i}')
        for condition in ('audio', 'silence'):
            validate_condition(row[condition], r)
        if row['audio']['waveform'] != row['silence']['waveform']:
            raise ValueError('audio/silence waveform length/mask metadata differs')

    def add(self, audio, silence):
        i = len(self.rows); r = self.records[i]
        row = sealed(dict(index=i, id=r['id'], record_sha256=r['record_sha256'],
                          run_sha256=self.identity, audio=audio, silence=silence))
        self.validate(row, i)
        append(self.path, row); self.rows.append(row)
