"""Prepare a sealed, ordered MCQ-only manifest from the original test.parquet.

Only PyArrow plus the Python standard library are required. Audio is inspected
with filesystem stat only. No waveform contents, tokenizer, models or scorer
are loaded. Ground truth is retained outside the explicit model_input object.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import stat
import sys
import tempfile
import time
import uuid
import zipfile

from .io_utils import canonical, digest, loads, publish, sha256_file, sync, write_json

PACKAGE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path('/hpc_stor03/sjtu_home/jinwei.zhang/data/MMAUpro')
FORMAT = 'mmau_pro_closed_ended_manifest_v1'
POLICY = {
    'excluded_categories': ['open', 'instruction following'],
    'choices': 'non-null list with len>1; preserve every original slot and duplicate',
    'order': 'original Parquet physical order; contiguous subset index plus original source index',
    'gold_filter': False,
    'model_input': 'original question plus ordered lowercase a).. labels; no gold/transcription/kwargs',
    'audio': 'ordered original dataset-relative paths; existing regular nonempty files; stat only',
    'future_scoring': 'MMAU/MMAR string_match transfer; NOT official MMAU-Pro NV-Embed scoring',
}
FILES = ('manifest.jsonl', 'excluded.jsonl', 'audio_inventory.jsonl')
ARTIFACTS = (*FILES, 'errors.jsonl')
REQUIRED = {'id', 'category', 'question', 'choices', 'answer', 'audio_path'}


def code_identity():
    paths = [*PACKAGE.glob('*.py'), PACKAGE.parent/'prepare_mmau_pro_mcq_manifest.py']
    return digest({p.name: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                   for p in sorted(paths)})


def content_identity(path):
    before = path.stat()
    value = {'bytes': before.st_size, 'sha256': sha256_file(path)}
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'input changed while hashing: {path}')
    return value


def parquet_rows(path):
    # Deliberately lazy: help/preview/import/verification of JSON need no ML stack.
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(path)
    if not REQUIRED.issubset(parquet.schema_arrow.names):
        raise ValueError(f'Parquet missing required columns: {sorted(REQUIRED-set(parquet.schema_arrow.names))}')
    for batch in parquet.iter_batches(batch_size=256):
        yield from batch.to_pylist()


def relative_path(value):
    if (not isinstance(value, str) or not value or '\x00' in value or '\\' in value
            or PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive
            or any(part in ('', '.', '..') for part in value.split('/'))):
        raise ValueError(f'expected an unambiguous dataset-relative POSIX audio path: {value!r}')
    return value


def zip_metadata(path):
    """Read the ZIP central directory only, never decompress audio members."""
    before = path.stat()
    entries = {}
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.is_dir():
                continue
            name = relative_path(item.filename)
            if name in entries:
                raise ValueError('duplicate ZIP file member: '+name)
            entries[name] = dict(relative_path=name, bytes=item.file_size, crc32=item.CRC)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('ZIP changed while reading central directory')
    return entries, dict(bytes=after.st_size, central_directory_sha256=digest(entries))


def audio_stat(root, relative, archive_entries=None):
    relative = relative_path(relative)
    resolved = (root/relative).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f'audio escapes configured root: {relative}')
    value = resolved.stat()
    if not stat.S_ISREG(value.st_mode) or value.st_size <= 0:
        raise ValueError(f'audio missing, nonregular or empty: {relative}')
    result = {'relative_path': relative, 'bytes': value.st_size}
    if archive_entries is not None:
        expected = archive_entries.get(relative)
        if expected is None or expected['bytes'] != value.st_size:
            raise ValueError(f'extracted audio path/size differs from ZIP: {relative}')
        result['archive_crc32'] = expected['crc32']  # Recorded ZIP metadata, not a recomputed audio CRC.
    return result


def exclusion_reason(row):
    category = row.get('category')
    if not isinstance(category, str) or not category.strip():
        raise ValueError('category must be a nonempty string')
    if category in POLICY['excluded_categories']:
        return 'excluded_category_'+category.replace(' ', '_')
    choices = row.get('choices')
    if choices is None:
        return 'missing_choices'
    if not isinstance(choices, list):
        raise ValueError('choices must be a list or null; no string-to-list guessing')
    if len(choices) <= 1:
        return 'fewer_than_two_choices'
    return None


def make_record(row, source_index, subset_index, root, inventory, archive_entries=None):
    for field in ('question', 'answer'):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f'selected MCQ {field} must be a nonempty string')
    if any(not isinstance(choice, str) for choice in row['choices']):
        raise ValueError('selected MCQ choices must contain strings; empty strings and duplicates are retained')
    paths = row.get('audio_path')
    if not isinstance(paths, list) or not paths:
        raise ValueError('selected MCQ audio_path must be a nonempty ordered list')
    audio = []
    for path in paths:
        path = relative_path(path)
        if path not in inventory:
            inventory[path] = audio_stat(root, path, archive_entries)
        audio.append(dict(inventory[path]))
    prompt = (row['question'].strip()+' '+' '.join(
        f'{chr(ord("a")+i)}) {choice.strip()}' for i, choice in enumerate(row['choices']))).strip()
    result = dict(row_index=subset_index, source_row_index=source_index, id=row['id'],
        category=row['category'], question=row['question'], choices=row['choices'], answer=row['answer'],
        audio_paths=paths, audio=audio, model_input={'prompt': prompt, 'audio_paths': paths},
        source_record_sha256=digest(row), original_record=row)
    # This also rejects unsupported/nonfinite metadata instead of silently changing it.
    result['record_sha256'] = digest(result)
    return result


def collect(parquet, root, archive_entries=None):
    selected, excluded, errors, inventory, seen = [], [], [], {}, set()
    source_counts, selected_counts, reasons = Counter(), Counter(), Counter()
    choice_counts, audio_counts, length_counts = Counter(), Counter(), Counter()
    total = 0
    for index, row in enumerate(parquet_rows(parquet)):
        total += 1
        try:
            sample_id = row.get('id')
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError('id must be a nonempty string')
            if sample_id in seen:
                raise ValueError('duplicate original id: '+sample_id)
            seen.add(sample_id)
            reason = exclusion_reason(row)
            source_counts[row['category']] += 1
            if reason:
                excluded.append(dict(source_row_index=index, id=sample_id, category=row['category'],
                    reason=reason, choices_count=len(row['choices']) if isinstance(row.get('choices'), list) else None,
                    source_record_sha256=digest(row)))
                reasons[reason] += 1
            else:
                item = make_record(row, index, len(selected), root, inventory, archive_entries)
                selected.append(item)
                selected_counts[row['category']] += 1
                choice_counts[str(len(row['choices']))] += 1
                audio_counts[str(len(row['audio_path']))] += 1
                length_counts[str(row.get('length_type'))] += 1
        except (ValueError, OSError, TypeError) as error:
            errors.append(dict(source_row_index=index, id=row.get('id'), error=str(error)))
        if total % 1000 == 0:
            print(f'[MMAU-Pro MCQ] scanned={total} kept={len(selected)} excluded={len(excluded)} errors={len(errors)}', flush=True)
    if total == 0:
        errors.append({'error': 'empty source Parquet'})
    if not selected:
        errors.append({'error': 'no valid selected MCQ rows'})
    statistics = dict(source_rows=total, selected_rows=len(selected), excluded_rows=len(excluded),
        invalid_rows=len(errors), source_categories=dict(sorted(source_counts.items())),
        selected_categories=dict(sorted(selected_counts.items())), exclusion_reasons=dict(sorted(reasons.items())),
        choices_count=dict(sorted(choice_counts.items())), audio_count=dict(sorted(audio_counts.items())),
        length_type=dict(sorted(length_counts.items())), unique_audio_files=len(inventory),
        unique_audio_bytes=sum(x['bytes'] for x in inventory.values()))
    if not errors and len(selected)+len(excluded) != total:
        raise AssertionError('source coverage lost')
    return selected, excluded, list(inventory.values()), statistics, errors


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(canonical(row)+'\n')
        sync(handle)


def read_jsonl(path):
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        raise ValueError(f'incomplete JSONL: {path}')
    return [loads(line) for line in raw.decode('utf-8').splitlines()]


@contextmanager
def output_lock(output):
    path = output.parent/('.'+output.name+'.lock')
    owner = canonical({'pid': os.getpid(), 'token': uuid.uuid4().hex})
    with path.open('x', encoding='utf-8') as handle:
        handle.write(owner)
        sync(handle)
    try:
        yield
    finally:
        if path.read_text(encoding='utf-8') != owner:
            raise ValueError('output lock ownership changed; lock retained')
        path.unlink()


def verify(parquet, audio_root, output, audio_zip=None):
    parquet, audio_root, output = parquet.resolve(strict=True), audio_root.resolve(strict=True), output.resolve(strict=True)
    if not audio_root.is_dir():
        raise ValueError('audio root must be a directory')
    manifest = loads((output/'manifest.json').read_text(encoding='utf-8'))
    seal = manifest.get('seal_sha256')
    if (seal != digest({k: v for k, v in manifest.items() if k != 'seal_sha256'})
            or manifest.get('format') != FORMAT or manifest.get('status') != 'MCQ_MANIFEST_READY'
            or manifest.get('policy') != POLICY or manifest.get('implementation_sha256') != code_identity()):
        raise ValueError('manifest format/seal/policy/implementation mismatch')
    before = content_identity(parquet)
    if before != manifest['source_parquet']:
        raise ValueError('source Parquet content identity differs')
    archive_entries, archive_identity = zip_metadata(audio_zip) if audio_zip is not None else (None, None)
    if archive_identity != manifest.get('source_zip'):
        raise ValueError('ZIP source identity differs; supply the same --audio-zip policy as preparation')
    if set(manifest['files']) != set(ARTIFACTS):
        raise ValueError('manifest artifact inventory differs')
    for name, identity in manifest['files'].items():
        if content_identity(output/name) != identity:
            raise ValueError('manifest artifact changed: '+name)
    selected, excluded, inventory, statistics, errors = collect(parquet, audio_root, archive_entries)
    if errors:
        raise ValueError('source/audio validation failed: '+canonical(errors[:10]))
    for name, expected in zip(FILES, (selected, excluded, inventory)):
        if read_jsonl(output/name) != expected:
            raise ValueError('manifest selection/order/metadata/audio stat differs: '+name)
    if read_jsonl(output/'errors.jsonl'):
        raise ValueError('successful manifest must have zero input errors')
    if (statistics != manifest['statistics'] or content_identity(parquet) != before
            or (audio_zip is not None and zip_metadata(audio_zip)[1] != archive_identity)):
        raise ValueError('statistics/source changed during verification')
    return dict(status='MCQ_MANIFEST_VERIFIED', rows=len(selected), excluded_rows=len(excluded),
        unique_audio_files=len(inventory), manifest_seal_sha256=seal,
        audio_check='exists/regular/nonempty/size_only; no decode or audio-content hash',
        gpu_used=False, model_loaded=False, scoring_run=False)


def prepare(parquet, audio_root, output, audio_zip=None):
    parquet, audio_root = parquet.resolve(strict=True), audio_root.resolve(strict=True)
    if not audio_root.is_dir():
        raise ValueError('audio root must be a directory')
    if output.is_symlink():
        raise ValueError('output must not be a symlink')
    output = output.resolve()
    if (output == audio_root or output in audio_root.parents or output == parquet
            or output in parquet.parents):
        raise ValueError('output must not replace an input file/root or its ancestor')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        if output.exists():
            result = verify(parquet, audio_root, output, audio_zip)
            return dict(result, status='MCQ_MANIFEST_READY', reused_completed_output=True, output_dir=str(output))
        stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'.building-', dir=output.parent))
        started = time.monotonic()
        try:
            implementation = code_identity()
            before = content_identity(parquet)
            archive_entries, archive_identity = zip_metadata(audio_zip) if audio_zip is not None else (None, None)
            selected, excluded, inventory, statistics, errors = collect(parquet, audio_root, archive_entries)
            for name, rows in zip(FILES, (selected, excluded, inventory)):
                write_jsonl(stage/name, rows)
            write_jsonl(stage/'errors.jsonl', errors)
            if errors:
                raise ValueError(f'{len(errors)} invalid inputs; see {stage}/errors.jsonl; no final manifest published')
            if (content_identity(parquet) != before or code_identity() != implementation
                    or (audio_zip is not None and zip_metadata(audio_zip)[1] != archive_identity)):
                raise ValueError('source or implementation changed during preparation')
            # Verify stat-only inputs again before sealing, without opening audio contents.
            if any(audio_stat(audio_root, row['relative_path'], archive_entries) != row for row in inventory):
                raise ValueError('audio stat changed during preparation')
            manifest = dict(format=FORMAT, status='MCQ_MANIFEST_READY', policy=POLICY,
                implementation_sha256=implementation, source_parquet=before, source_zip=archive_identity, statistics=statistics,
                files={name: content_identity(stage/name) for name in ARTIFACTS},
                source_order='original Parquet physical order', paths='relative to --audio-root; original ordered list retained',
                audio_check='stat-only; no decoded-waveform or audio-content integrity claim',
                zip_check='central directory identity and extracted size; audio CRC is not recomputed',
                intended_scoring='transferred MMAU/MMAR string_match; NOT official MMAU-Pro score',
                gpu_used=False, model_loaded=False, scoring_run=False)
            manifest['seal_sha256'] = digest(manifest)
            write_json(stage/'manifest.json', manifest)
            report = dict(status='MCQ_MANIFEST_READY', statistics=statistics,
                manifest_seal_sha256=manifest['seal_sha256'], source_parquet=str(parquet), audio_root=str(audio_root),
                output_dir=str(output), seconds=round(time.monotonic()-started, 3),
                new_audio_files_written=0, audio_decode_run=False, audio_content_hash_run=False,
                gpu_used=False, model_loaded=False, scoring_run=False)
            write_json(stage/'prepare_report.json', report)
            publish(stage, output)
            return report
        except BaseException as error:
            if stage.exists():
                write_json(stage/'failure_report.json', dict(status='FAILED', error=str(error),
                    retained_staging=str(stage), final_published=False))
            raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'verify'):
        child = sub.add_parser(name)
        child.add_argument('--dataset-dir', type=Path, default=DEFAULT_ROOT)
        child.add_argument('--parquet', type=Path)
        child.add_argument('--audio-root', type=Path)
        child.add_argument('--audio-zip', type=Path, help='Optional explicit ZIP; otherwise use dataset-dir/data.zip when present')
        child.add_argument('--output-dir', type=Path)
        child.add_argument('--check-args', action='store_true')
    return p


def main(argv=None):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    args = parser().parse_args(argv)
    parquet = args.parquet or args.dataset_dir/'test.parquet'
    root = args.audio_root or args.dataset_dir
    output = args.output_dir or args.dataset_dir/'manifests/mcq_textmatch_v1'
    if args.check_args:
        print(json.dumps(dict(command=args.command, parquet=str(parquet), audio_root=str(root),
            audio_zip=str(args.audio_zip or args.dataset_dir/'data.zip'), zip_optional_if_default_missing=args.audio_zip is None,
            output_dir=str(output), policy=POLICY, gpu_used=False, model_loaded=False,
            dependency='PyArrow required only when executing prepare/verify'), ensure_ascii=False))
        return 0
    try:
        archive = args.audio_zip or (args.dataset_dir/'data.zip' if (args.dataset_dir/'data.zip').exists() else None)
        result = prepare(parquet, root, output, archive) if args.command == 'prepare' else verify(parquet, root, output, archive)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    except Exception as error:
        print(json.dumps({'status': 'FAILED', 'error': str(error)}, ensure_ascii=False), file=sys.stderr, flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
