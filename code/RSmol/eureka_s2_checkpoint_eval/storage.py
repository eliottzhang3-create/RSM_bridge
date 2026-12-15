"""Eureka-specific durable records and output ownership; no Samsone token rules."""
from contextlib import contextmanager
import json
import os
import time
from eureka_audio import common

@contextmanager
def output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.eureka.lock').open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)

def claim(directory, binding):
    path = directory/'run_config.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != binding:
            raise ValueError('Eureka model/input/code/environment/protocol identity changed; use a new directory')
    elif any(p.name != '.eureka.lock' for p in directory.iterdir()):
        raise FileExistsError('refusing unowned nonempty output')
    else:
        common.write_json(path, binding)

def append_line(path, obj):
    with path.open('ab') as f:
        f.write((json.dumps(obj, ensure_ascii=False, allow_nan=False)+'\n').encode('utf-8'))
        f.flush(); os.fsync(f.fileno())

def recover(path):
    if not path.exists():
        return []
    rows, offset = [], 0
    with path.open('r+b') as f:
        while line := f.readline():
            if not line.endswith(b'\n'):
                path.with_name(path.name+f'.partial-{time.time_ns()}.bin').write_bytes(line)
                f.truncate(offset); f.flush(); os.fsync(f.fileno()); break
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('nonobject row')
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f'corrupt complete row at {offset}') from exc
            rows.append(row); offset += len(line)
    return rows

def validate_generation(g, limit):
    ids = g.get('generated_token_ids')
    if (not isinstance(ids, list) or not 1 <= len(ids) <= limit
            or any(type(i) is not int or not 0 <= i < common.VOCAB for i in ids)):
        raise ValueError('invalid Eureka model token IDs')
    decoded = [i for i in ids if i < common.TOKENIZER_SIZE]
    if (g.get('max_new_tokens') != limit or not isinstance(g.get('generated_text'), str)
            or g.get('decoded_token_ids') != decoded
            or g.get('filtered_token_count') != len(ids)-len(decoded)
            or (common.EOS in ids and ids.index(common.EOS) != len(ids)-1)
            or g.get('stop_reason') != ('eos_token' if ids[-1] == common.EOS else 'max_new_tokens')
            or (ids[-1] != common.EOS and len(ids) != limit)
            or g.get('audio_encoder_calls') != 1):
        raise ValueError('invalid Eureka decode/stopping/encoder record')
    detail = g.get('input', {})
    prompt, types, positions = (detail.get(k) for k in ('prompt_token_ids', 'token_type_ids', 'audio_positions'))
    if (not isinstance(prompt, list) or not prompt or not isinstance(types, list) or len(types) != len(prompt)
            or any(type(i) is not int or not 0 <= i < common.VOCAB for i in prompt)
            or any(type(i) is not int or i not in (0, 3) for i in types)
            or not positions or positions != [i for i, v in enumerate(types) if v == 3]
            or len(positions) != detail.get('audio_tokens')
            or g.get('full_prefix_lengths') != list(range(len(prompt),len(prompt)+len(ids)))
            or g.get('external_cache') is not False or g.get('blocks_per_forward') not in (28,42)):
        raise ValueError('invalid Eureka full-prefix input record')
    if (positions != list(range(positions[0], positions[0]+len(positions)))
            or positions[0] == 0 or positions[-1] >= len(prompt)-1
            or any(prompt[i] != common.TOKENS['<|audio_pad|>'] for i in positions)
            or prompt[positions[0]-1] != common.TOKENS['<|audio_start|>']
            or prompt[positions[-1]+1] != common.TOKENS['<|audio_end|>']):
        raise ValueError('invalid audio token boundaries')

class Journal:
    def __init__(self, directory, catalog, limit):
        self.path, self.progress = directory/'raw_generations.jsonl', directory/'progress.jsonl'
        self.catalog, self.limit = catalog, limit
        self.rows = recover(self.path)
        if len(self.rows) > len(catalog):
            raise ValueError('too many raw rows')
        for i, row in enumerate(self.rows):
            if (row.get('row_index') != i or row.get('sample') != catalog[i]
                    or row.get('record_sha256') != common.sha({k: v for k, v in row.items() if k != 'record_sha256'})):
                raise ValueError(f'saved row identity/hash mismatch: {i}')
            validate_generation(row['generation'], limit)
        events = recover(self.progress)
        if len(events) > len(self.rows) or any(e != self.event(self.rows[i]) for i, e in enumerate(events)):
            raise ValueError('progress conflicts with durable raw')
        for row in self.rows[len(events):]:
            append_line(self.progress, self.event(row))

    @staticmethod
    def event(row):
        return dict(row_index=row['row_index'], id=row['sample']['id'], record_sha256=row['record_sha256'])

    def append(self, sample, generation):
        if sample['row_index'] != len(self.rows) or sample != self.catalog[len(self.rows)]:
            raise ValueError('noncontiguous or changed sample')
        validate_generation(generation, self.limit)
        row = dict(row_index=len(self.rows), sample=sample, generation=generation)
        row['record_sha256'] = common.sha(row)
        append_line(self.path, row); self.rows.append(row)
        append_line(self.progress, self.event(row))
