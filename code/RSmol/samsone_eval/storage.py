"""Durable raw records; resume validates complete rows and preserves partial tails."""
import json
import os
import time

from samsone_stage1 import common
from mizar_s1_ced_reasonaqa5000_eval.storage import output_lock, claim_output


def recover(path):
    if not path.exists():
        return []
    rows, offset = [], 0
    with path.open('r+b') as stream:
        while line := stream.readline():
            if not line.endswith(b'\n'):
                backup = path.with_name(path.name+f'.partial-{time.time_ns()}.bin')
                backup.write_bytes(line)
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                break
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('record must be an object')
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'corrupt complete record at byte {offset}: {path}') from exc
            rows.append(row)
            offset += len(line)
    return rows


def validate_generation(generation):
    ids = generation.get('generated_token_ids')
    if (not isinstance(generation.get('generated_text'), str) or not isinstance(ids, list)
            or not 1 <= len(ids) <= 100 or any(type(i) is not int or not 0 <= i < 34111 for i in ids)
            or (0 in ids and ids.index(0) != len(ids)-1)
            or generation.get('stop_reason') != ('eos_token' if ids[-1] == 0 else 'max_new_tokens')
            or (ids[-1] != 0 and len(ids) != 100)):
        raise ValueError('invalid Samsone generated text/token IDs/stopping record')


def append_line(path, value):
    encoded = (json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8')
    with path.open('ab') as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


class Journal:
    def __init__(self, directory, catalog):
        self.path, self.progress = directory/'raw_generations.jsonl', directory/'progress.jsonl'
        self.rows = recover(self.path)
        if len(self.rows) > len(catalog):
            raise ValueError('more saved rows than benchmark inputs')
        for index, row in enumerate(self.rows):
            if (row.get('sample') != catalog[index] or row.get('row_index') != index
                    or row.get('record_sha256') != common.sha({k: v for k, v in row.items() if k != 'record_sha256'})):
                raise ValueError(f'saved row identity/content mismatch: {index}')
            validate_generation(row['generation'])
        progress = recover(self.progress)
        if len(progress) > len(self.rows):
            raise ValueError('progress exceeds durable raw records')
        for i, row in enumerate(progress):
            if row != self.event(self.rows[i]):
                raise ValueError(f'progress conflicts with raw record: {i}')
        # A crash after durable raw but before progress is safely repaired.
        for row in self.rows[len(progress):]:
            append_line(self.progress, self.event(row))

    @staticmethod
    def event(row):
        return dict(row_index=row['row_index'], id=row['sample']['id'], record_sha256=row['record_sha256'])

    def append(self, sample, generation):
        if sample['row_index'] != len(self.rows):
            raise ValueError('generation rows must be contiguous')
        validate_generation(generation)
        row = dict(row_index=len(self.rows), sample=sample, generation=generation)
        row['record_sha256'] = common.sha(row)
        append_line(self.path, row)
        self.rows.append(row)
        append_line(self.progress, self.event(row))
