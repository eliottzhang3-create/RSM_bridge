"""Durable ordered generation journal, process locks and fixed reply parsing."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time
from . import config as c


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
                raise RuntimeError('another process owns '+str(path)) from e
        else:
            import fcntl
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise RuntimeError('another process owns '+str(path)) from e
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def parse_reply(text):
    opens, closes = text.count('<answer>'), text.count('</answer>')
    if opens == closes == 1:
        match = re.search(r'<answer>(.*?)</answer>', text, re.S)
        if match:
            reply = match.group(1).strip()
            status = 'valid' if reply else 'empty_answer'
        else:
            reply, status = '', 'unclosed_or_reversed_answer'
    else:
        reply = ''
        status = 'missing_answer' if opens == closes == 0 else 'multiple_answers' if max(opens, closes) > 1 else 'unclosed_answer'
    formatted = re.fullmatch(r'\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*', text, re.S)
    valid_format = bool(formatted and formatted.group(1).strip() and status == 'valid'
                        and text.count('<think>') == text.count('</think>') == 1)
    return dict(reply=reply, answer_status=status, full_format_valid=valid_format)


def bind(output, binding):
    output.mkdir(parents=True, exist_ok=True)
    path = output/'run_config.json'
    if path.exists():
        if c.read_json(path) != binding:
            raise ValueError('output already belongs to different model/data/code/protocol/environment')
    elif any(p.name not in {'.generation.lock', 'failure.json'} for p in output.iterdir()):
        raise ValueError('unbound output is not empty')
    else:
        c.write_json(path, binding)


def recover(path, binding, catalog):
    if not path.exists():
        return []
    raw, rows, valid = path.read_bytes(), [], 0
    for line in raw.splitlines(keepends=True):
        if not line.endswith(b'\n'):
            path.with_name(path.name+f'.before-repair-{time.time_ns()}.bak').write_bytes(raw)
            with path.open('r+b') as f:
                f.truncate(valid); f.flush(); os.fsync(f.fileno())
            break
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError) as e:
            raise ValueError('corrupt complete generation row') from e
        body = {k: v for k, v in value.items() if k != 'checksum'}
        row = value.get('row', {})
        if (set(value) != {'binding_sha256', 'row', 'checksum'} or value['binding_sha256'] != binding
                or c.sha(body) != value['checksum'] or len(rows) >= len(catalog)
                or row.get('row_index') != len(rows) or row.get('utt_id') != catalog[len(rows)]['utt_id']):
            raise ValueError('generation journal identity/checksum/order differs')
        validate_row(row)
        rows.append(row); valid += len(line)
    return rows


def validate_row(row):
    ids = row['generated_token_ids']
    if (not isinstance(ids, list) or not 1 <= len(ids) <= c.PROTOCOL['max_new_tokens']
            or any(type(i) is not int or not 0 <= i < 34111 for i in ids)
            or 0 in ids[:-1] or len(row['generated_original_token_ids']) != len(ids)
            or row['stop_reason'] != ('eos_token' if ids[-1] == 0 else 'max_new_tokens')
            or ids[-1] != 0 and len(ids) != c.PROTOCOL['max_new_tokens']
            or any(row.get(k) != v for k, v in parse_reply(row['generated_text']).items())
            or row.get('checked_forwards') != len(ids) or row.get('audio_encoder_calls') != 1
            or row.get('projector_calls') != 1 or row.get('prefix_tokens') != 59):
        raise ValueError('invalid generation record')
    if row['row_index'] == 0 and row.get('first_sample_check', {}).get('status') != 'PASS':
        raise ValueError('missing first-sample invariance/reference check')


def append(path, row, binding):
    validate_row(row)
    item = dict(binding_sha256=binding, row=row)
    item['checksum'] = c.sha(item)
    with path.open('ab') as f:
        f.write(c.canonical(item)+b'\n'); f.flush(); os.fsync(f.fileno())


def shared_inputs(folder, row):
    """Compare model-independent inputs only; trained audio/projector outputs may differ."""
    folder = Path(folder)/c.SEAL
    value = {k: row[k] for k in ('row_index', 'utt_id', 'input_fingerprints')}
    path = folder/f'{row["row_index"]:06d}.json'
    # Two independent GPU jobs may reach this short critical section together.
    for attempt in range(101):
        try:
            with lock(folder/f'{row["row_index"]:06d}.lock'):
                if path.exists():
                    if c.read_json(path) != value:
                        raise ValueError('cross-model waveform/features/prompt fingerprints differ')
                else:
                    c.write_json(path, value)
            return
        except RuntimeError:
            if attempt == 100:
                raise
            time.sleep(.05)


def finalize(output, rows, catalog, binding, model_audit):
    from collections import Counter
    if (len(rows) != c.ROWS or [r['utt_id'] for r in rows] != [r['utt_id'] for r in catalog]
            or dict(Counter(r['source'] for r in rows)) != c.COUNTS):
        raise ValueError('cannot export incomplete emotion coverage')
    for row in rows:
        validate_row(row)
    predictions = {r['utt_id']: r['reply'] for r in rows}
    c.write_json(output/'predictions_for_judge.json', predictions)
    report = dict(status='GENERATION_PASS', rows=len(rows), skipped=0, binding_sha256=binding,
        counts=dict(Counter(r['source'] for r in rows)),
        answer_status=dict(Counter(r['answer_status'] for r in rows)),
        full_format_valid=sum(r['full_format_valid'] for r in rows),
        stop_reasons=dict(Counter(r['stop_reason'] for r in rows)),
        generated_tokens=sum(len(r['generated_token_ids']) for r in rows),
        generation_seconds=sum(r['generation_seconds'] for r in rows),
        predictions_sha256=c.file_sha(output/'predictions_for_judge.json'),
        raw_generations_sha256=c.file_sha(output/'raw_generations.jsonl'),
        model_checkpoint_sha256=model_audit['checkpoint_sha256'],
        metadata_origin_verified=False, sample_equivalence_to_original_release='NOT_PROVEN',
        judge='NOT_RUN', sd_eval_score=None, meaning='complete execution and coverage, not response quality')
    c.write_json(output/'generation_report.json', report)
    return report
