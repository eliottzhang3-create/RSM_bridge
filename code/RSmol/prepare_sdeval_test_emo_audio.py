#!/usr/bin/env python3
"""CPU-only preparation from the completed SD-Eval test-emo audit.

RAVDESS references remain read-only. JL retains encoded audio bytes. MEAD is
stored as native-rate/native-channel FLOAT WAV with exact audited FP32 samples.
No model/torch/CUDA imports, network, resampling, mono conversion or API calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time

BASE = Path('/hpc_stor03/sjtu_home/jinwei.zhang/data/SDeval')
DEFAULT_AUDIT = BASE / 'audit_reports/test_emo_20261219_225704'
DEFAULT_OUTPUT = BASE / 'prepared/test_emo_audio_v1'
AUDITOR_SHA256 = 'eeba4cc9ebf8367fd8d3ab0f3a780734daed6da9819ffb01d813f846b037a874'
METADATA_SHA256 = 'feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac'
COUNTS = {'RAVDESS': 80, 'JL-Corpus': 384, 'MEAD': 825}
POLICY = {
    'format': 1, 'subset': 'test-emo', 'rows': 1289, 'counts': COUNTS,
    'metadata_sha256': METADATA_SHA256, 'auditor_sha256': AUDITOR_SHA256,
    'ravdess': 'reference original WAV, exact encoded and decoded hash',
    'jl': 'extract exact encoded bytes; no re-encoding',
    'mead': 'native sample-rate/channels FLOAT little-endian WAV; exact audited FP32 samples',
    'resample': False, 'mono': False, 'normalize': False, 'denoise': False,
    'crop': False, 'max_seconds': 30, 'permanent_m4a': False,
}
LIMIT = 64 * 1024 * 1024


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return sha_bytes(canonical(value))


def load_json_bytes(data):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f'duplicate JSON key: {k}')
            result[k] = v
        return result
    return json.loads(data.decode('utf-8-sig'), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f'invalid JSON constant: {x}')))


def emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def error_text(exc):
    text = f'{type(exc).__name__}: {exc}'
    if isinstance(exc, subprocess.CalledProcessError):
        stderr = exc.stderr.decode(errors='replace') if isinstance(exc.stderr, bytes) else str(exc.stderr or '')
        text += '\n' + stderr[-3000:]
    return text


def atomic_json(path, value):
    temp = path.with_name(path.name + '.partial')
    backup_partial(temp)
    with temp.open('xb') as stream:
        stream.write(canonical(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def backup_partial(path):
    if path.exists():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'unsafe partial path: {path}')
        os.rename(path, path.with_name(path.name + f'.interrupted-{time.time_ns()}.bak'))


def stat_id(path):
    s = path.stat()
    if not path.is_file() or s.st_size <= 0:
        raise ValueError(f'input missing/empty/nonregular: {path}')
    return {'bytes': s.st_size, 'mtime_ns': s.st_mtime_ns}


def safe_relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError(f'invalid relative path: {value!r}')
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError(f'unsafe relative path: {value!r}')
    return str(p)


def saved_relative(path, old_root):
    # Bind relative identity, not HPC mount spelling or cross-node inode/device.
    old = PurePosixPath(str(old_root).replace('\\', '/'))
    p = PurePosixPath(str(path).replace('\\', '/'))
    if '..' in p.parts:
        raise ValueError('parent traversal in recorded input path')
    return safe_relative(str(p.relative_to(old)))


def within(root, relative):
    relative = safe_relative(relative)
    path = root.joinpath(*PurePosixPath(relative).parts)
    resolved = path.resolve()
    if root.resolve() not in resolved.parents:
        raise ValueError(f'path escapes designated root: {path}')
    return path


@contextmanager
def output_lock(output):
    lock = output / '.prepare.lock'
    if lock.is_symlink():
        raise ValueError('output lock is a symlink')
    with lock.open('a+b') as stream:
        stream.seek(0, 2)
        if not stream.tell():
            stream.write(b'0')
            stream.flush()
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


def code_identity():
    sibling = Path(__file__).with_name('audit_sdeval_test_emo.py')
    return {'prepare': file_sha(Path(__file__)), 'auditor': file_sha(sibling)}


def validate_inputs(root, audit_dir, policy=POLICY):
    summary_raw = (audit_dir / 'summary.json').read_bytes()
    audit_raw = (audit_dir / 'records.jsonl').read_bytes()
    metadata_raw = (root / 'test-emo.json').read_bytes()
    summary = load_json_bytes(summary_raw)
    if (summary.get('status') != 'AUDIT_READY' or summary.get('audit_format') != 1
            or summary.get('scope') != 'offline_CPU_selected_test_emo_audio_admission'
            or summary.get('script_sha256') != policy['auditor_sha256']
            or summary.get('metadata_sha256') != policy['metadata_sha256']
            or summary.get('expected_rows') != policy['rows'] or summary.get('metadata_rows') != policy['rows']
            or summary.get('rows_checked') != policy['rows'] or summary.get('rows_passed') != policy['rows']
            or summary.get('error_count') != 0 or summary.get('failed_by_source') != {}
            or summary.get('expected_by_source') != policy['counts']
            or summary.get('passed_by_source') != policy['counts']):
        raise ValueError('audit is not the completed approved test-emo audit/recipe/counts')
    if sha_bytes(metadata_raw) != policy['metadata_sha256'] or sha_bytes(audit_raw) != summary.get('records_sha256'):
        raise ValueError('metadata/audit records content differs from audit binding')
    if not audit_raw.endswith(b'\n'):
        raise ValueError('audit records have an incomplete final row')
    code = code_identity()
    if code['auditor'] != policy['auditor_sha256']:
        raise ValueError('local auditor source differs from completed audit; do not modify or rerun old audit')
    sibling = Path(__file__).with_name('audit_sdeval_test_emo.py')
    spec = importlib.util.spec_from_file_location('_sdeval_completed_auditor', sibling)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = load_json_bytes(metadata_raw)
    expected, counts = module.validate_metadata(metadata, policy['rows'])
    if dict(counts) != policy['counts']:
        raise ValueError('metadata source distribution changed')
    records = [load_json_bytes(line) for line in audit_raw.splitlines()]
    if len(records) != len(expected):
        raise ValueError('audit record count differs from metadata')
    for actual, wanted in zip(records, expected):
        if actual.get('status') != 'PASS' or any(actual.get(k) != v for k, v in wanted.items() if k != 'key'):
            raise ValueError(f'audit row order/metadata identity differs: {wanted["row_index"]}')
        info = actual.get('audio', {})
        if (info.get('finite') is not True or info.get('all_zero') is not False
                or type(info.get('sample_rate')) is not int or type(info.get('channels')) is not int
                or type(info.get('decoded_frames')) is not int
                or not 0 < info.get('duration_seconds', 0) <= policy['max_seconds']):
            raise ValueError('audited decoded audio admission is invalid')
        for field in ('encoded_sha256', 'decoded_float32_sha256'):
            if not isinstance(info.get(field), str) or len(info[field]) != 64:
                raise ValueError(f'missing audio {field}')
        loc = actual.get('locator', {})
        rel = saved_relative(loc['path'], summary['root'])
        prefix = {'RAVDESS': '1', 'JL-Corpus': '2', 'MEAD': '3'}[wanted['source']]
        if PurePosixPath(rel).parts[0] != prefix:
            raise ValueError('source locator points at the wrong corpus')
        if wanted['source'] == 'RAVDESS':
            if loc.get('kind') != 'file' or PurePosixPath(rel).name != wanted['key']:
                raise ValueError('RAVDESS filename/locator mismatch')
        elif wanted['source'] == 'JL-Corpus':
            if (loc.get('kind') != 'parquet_bytes' or loc.get('index') != wanted['key']
                    or type(loc.get('row')) is not int or loc['row'] < 0 or not rel.endswith('.parquet')):
                raise ValueError('JL index/row/locator mismatch')
        else:
            actor, member = wanted['key']
            if (loc.get('kind') != 'tar_member' or loc.get('actor') != actor
                    or safe_relative(loc.get('member')) != member
                    or PurePosixPath(rel).name != 'audio.tar' or PurePosixPath(rel).parent.name != actor
                    or type(loc.get('offset_data')) is not int or loc['offset_data'] < 0):
                raise ValueError('MEAD actor/emotion/intensity/clip/offset mismatch')
        actual['_source_relative'] = rel
    tracked = {}
    for saved, identity in summary.get('input_files_stat', {}).items():
        rel = saved_relative(saved, summary['root'])
        if rel in tracked and tracked[rel] != identity:
            raise ValueError('conflicting aliased source identity')
        if (set(identity) != {'bytes', 'mtime_ns'} or type(identity['bytes']) is not int
                or type(identity['mtime_ns']) is not int):
            raise ValueError('invalid audit container stat identity')
        tracked[rel] = identity
    if not {'test-emo.json', *(r['_source_relative'] for r in records)} <= set(tracked):
        raise ValueError('audit input stat inventory does not cover every selected source')
    binding = {'policy': policy, 'code': code, 'summary_sha256': sha_bytes(summary_raw),
        'audit_records_sha256': sha_bytes(audit_raw), 'metadata_sha256': sha_bytes(metadata_raw)}
    return {'summary': summary, 'records': records, 'metadata': metadata, 'tracked': tracked,
        'binding': binding, 'raw': {'audit_summary.json': summary_raw, 'audit_records.jsonl': audit_raw,
                                  'test-emo.json': metadata_raw}}


def check_source_stats(root, tracked):
    for rel, expected in tracked.items():
        if stat_id(within(root, rel)) != expected:
            raise ValueError(f'audited source size/mtime changed: {rel}')


def load_dependencies():
    import numpy as np
    import soundfile as sf
    return np, sf


def pcm_hash(waveform, np):
    return sha_bytes(np.asarray(waveform, dtype='<f4', order='C').tobytes())


def validate_pcm(waveform, rate, audited, np):
    if (waveform.ndim != 2 or list(waveform.shape) != [audited['decoded_frames'], audited['channels']]
            or rate != audited['sample_rate'] or not np.isfinite(waveform).all()
            or not np.any(waveform) or not 0 < waveform.shape[0]/rate <= 30
            or pcm_hash(waveform, np) != audited['decoded_float32_sha256']):
        raise ValueError('decoded samples/rate/channels/frames/hash differ from completed audit; no approximation accepted')


def decode(encoded, record, scratch, np, sf, ffmpeg, ffprobe, timeout):
    info = record['audio']
    if len(encoded) != info['encoded_bytes'] or sha_bytes(encoded) != info['encoded_sha256']:
        raise ValueError('selected encoded audio bytes differ from completed audit')
    if info['decode_backend'] == 'soundfile':
        waveform, rate = sf.read(io.BytesIO(encoded), dtype='float32', always_2d=True)
    elif info['decode_backend'] == 'ffmpeg_native_rate_no_normalization':
        temporary = scratch / 'current.m4a'
        backup_partial(temporary)
        with temporary.open('xb') as stream:
            stream.write(encoded)
        try:
            probe = subprocess.run([ffprobe, '-v', 'error', '-show_streams', '-of', 'json', str(temporary)],
                capture_output=True, check=True, timeout=timeout)
            streams = [x for x in load_json_bytes(probe.stdout)['streams'] if x.get('codec_type') == 'audio']
            if len(streams) != 1:
                raise ValueError('expected exactly one M4A audio stream')
            rate, channels = int(streams[0]['sample_rate']), int(streams[0]['channels'])
            if rate != info['sample_rate'] or channels != info['channels']:
                raise ValueError('M4A stream rate/channels differ from audit')
            duration = streams[0].get('duration')
            if duration is not None and (not math.isfinite(float(duration)) or float(duration) > 31):
                raise ValueError('M4A duration is invalid')
            # Exactly the audited command, including its safety cap. Exact frame
            # count/hash and <=30s are checked; a capped long file cannot pass.
            output = subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-v', 'error', '-xerror',
                '-i', str(temporary), '-map', '0:a:0', '-vn', '-t', '31', '-f', 'f32le',
                '-acodec', 'pcm_f32le', 'pipe:1'], capture_output=True, check=True, timeout=timeout)
            waveform = np.frombuffer(output.stdout, dtype='<f4').reshape(-1, channels)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        raise ValueError(f'unsupported audited decoding backend: {info["decode_backend"]}')
    validate_pcm(waveform, rate, info, np)
    return waveform, rate


class SourceReader:
    def __init__(self, root):
        self.root, self.cache, self.kind = root, OrderedDict(), {}
        self.groups = OrderedDict()
    def close(self):
        for reader in self.cache.values():
            close = getattr(reader, 'close', None)
            if close:
                close()
        self.cache.clear()
        self.groups.clear()
    def reader(self, record):
        rel = record['_source_relative']
        if rel not in self.cache:
            path = within(self.root, rel)
            if record['source'] == 'JL-Corpus':
                import pyarrow.parquet as pq
                self.cache[rel] = pq.ParquetFile(path)
            else:
                self.cache[rel] = tarfile.open(path, 'r:*')
            if len(self.cache) > 3:
                _, old = self.cache.popitem(last=False)
                close = getattr(old, 'close', None)
                if close:
                    close()
        self.cache.move_to_end(rel)
        return self.cache[rel]
    def encoded(self, record):
        loc = record['locator']
        if record['source'] == 'RAVDESS':
            path = within(self.root, record['_source_relative'])
            if not 0 < path.stat().st_size <= LIMIT:
                raise ValueError('RAVDESS input size outside admission')
            return path.read_bytes()
        reader = self.reader(record)
        if record['source'] == 'JL-Corpus':
            wanted, offset, row_group = loc['row'], 0, None
            for i in range(reader.metadata.num_row_groups):
                n = reader.metadata.row_group(i).num_rows
                if offset <= wanted < offset+n:
                    row_group = i
                    break
                offset += n
            if row_group is None:
                raise ValueError('audited JL row is outside Parquet')
            key = (record['_source_relative'], row_group)
            if key not in self.groups:
                self.groups[key] = reader.read_row_group(row_group, columns=['index', 'audio'])
                if len(self.groups) > 2:
                    self.groups.popitem(last=False)
            self.groups.move_to_end(key)
            item = self.groups[key].slice(wanted-offset, 1).to_pylist()[0]
            if item['index'] != loc['index']:
                raise ValueError('audited JL row/index changed')
            data = item['audio'].get('bytes') if isinstance(item['audio'], dict) else None
            if not isinstance(data, bytes) or not 0 < len(data) <= LIMIT:
                raise ValueError('JL encoded audio.bytes missing/invalid')
            return data
        matches = [m for m in reader.getmembers() if str(PurePosixPath(m.name)) == safe_relative(loc['member'])]
        if len(matches) != 1 or not matches[0].isfile():
            raise ValueError('audited MEAD member missing/duplicate/nonregular')
        member = matches[0]
        if member.offset_data != loc['offset_data'] or not 0 < member.size <= LIMIT:
            raise ValueError('MEAD member offset/size differs from audit')
        with reader.extractfile(member) as stream:
            data = stream.read(LIMIT+1)
        if len(data) != member.size:
            raise ValueError('incomplete MEAD member')
        return data


def expected_row(record, metadata):
    loc = dict(record['locator'])
    loc['path'] = record['_source_relative']
    return {'row_index': record['row_index'], 'utt_id': record['utt_id'], 'source': record['source'],
        'official_wav_path': record['official_wav_path'], 'metadata_record_sha256': record['metadata_record_sha256'],
        'transcript': metadata['transcript'], 'info': metadata['info'], 'dataset_name': metadata['dataset_name'],
        'target': metadata['target'], 'source_locator': loc, 'audited_audio': record['audio']}


def resolve_audio(row, root, output):
    audio = row['prepared_audio']
    if audio['storage'] not in {'source_root', 'prepared_root'}:
        raise ValueError('unknown audio storage root')
    return within(root if audio['storage'] == 'source_root' else output, audio['path'])


def verify_row(row, record, metadata, root, output, np, sf):
    wanted = expected_row(record, metadata)
    if any(row.get(k) != v for k, v in wanted.items()):
        raise ValueError('prepared row changed metadata/audit identity')
    audio = row['prepared_audio']
    if record['source'] == 'RAVDESS':
        expected_path = record['_source_relative']
        if audio['storage'] != 'source_root' or audio['path'] != expected_path:
            raise ValueError('RAVDESS must reference audited original file')
    else:
        allowed = [f'audio/{record["source"]}/{record["row_index"]:06d}{suffix}' for suffix in
                   (('.wav', '.flac') if record['source'] == 'JL-Corpus' else ('.wav',))]
        if audio['storage'] != 'prepared_root' or audio['path'] not in allowed:
            raise ValueError('prepared audio path is outside exact per-row namespace')
    path = resolve_audio(row, root, output)
    if path.stat().st_size != audio['bytes'] or file_sha(path) != audio['sha256']:
        raise ValueError(f'prepared/reference encoded audio changed: {path}')
    waveform, rate = sf.read(str(path), dtype='float32', always_2d=True)
    validate_pcm(waveform, rate, record['audio'], np)
    if record['source'] == 'MEAD':
        header = sf.info(str(path))
        if header.format not in {'WAV', 'WAVEX'} or header.subtype != 'FLOAT':
            raise ValueError('MEAD output must be FP32 FLOAT WAV')
    elif audio['sha256'] != record['audio']['encoded_sha256']:
        raise ValueError('RAVDESS/JL source encoding was altered')


def publish_audio(path, data=None, waveform=None, rate=None, sf=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return False  # An orphan published before a crash is verified, never overwritten.
    temp = path.with_name(path.name + '.partial')
    backup_partial(temp)
    if data is not None:
        with temp.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        sf.write(str(temp), waveform, rate, format='WAV', subtype='FLOAT', endian='LITTLE')
        with temp.open('r+b') as stream:
            stream.flush()
            os.fsync(stream.fileno())
    if path.exists():
        raise ValueError('unexpected concurrent output publication')
    os.replace(temp, path)
    return True


def materialize(record, metadata, root, output, reader, scratch, np, sf, ffmpeg, ffprobe, timeout):
    encoded = reader.encoded(record)
    waveform, rate = decode(encoded, record, scratch, np, sf, ffmpeg, ffprobe, timeout)
    row = expected_row(record, metadata)
    created = False
    if record['source'] == 'RAVDESS':
        relative, storage = record['_source_relative'], 'source_root'
        path, action = within(root, relative), 'reference_original'
    elif record['source'] == 'JL-Corpus':
        kind = sf.info(io.BytesIO(encoded)).format
        extension = '.wav' if kind in {'WAV', 'WAVEX', 'RF64'} else '.flac' if kind == 'FLAC' else None
        if extension is None:
            raise ValueError(f'JL original encoding {kind} is unsupported; no implicit re-encoding')
        relative, storage = f'audio/JL-Corpus/{record["row_index"]:06d}{extension}', 'prepared_root'
        path = within(output, relative)
        created = publish_audio(path, data=encoded)
        action = 'extract_original_encoded_bytes'
    else:
        relative, storage = f'audio/MEAD/{record["row_index"]:06d}.wav', 'prepared_root'
        path = within(output, relative)
        created = publish_audio(path, waveform=waveform, rate=rate, sf=sf)
        action = 'native_rate_channels_float32_wav'
    row['prepared_audio'] = {'storage': storage, 'path': relative, 'bytes': path.stat().st_size,
        'sha256': file_sha(path), 'action': action, 'decoded_samples_equal_audit': True}
    verify_row(row, record, metadata, root, output, np, sf)
    return row, created


def load_journal(path, binding):
    if not path.exists():
        return []
    raw, rows, valid_bytes = path.read_bytes(), [], 0
    for i, line in enumerate(raw.splitlines(keepends=True)):
        try:
            item = load_json_bytes(line)
        except (ValueError, UnicodeError):
            if not line.endswith(b'\n') and i == len(raw.splitlines(keepends=True))-1:
                backup = path.with_name(path.name+f'.before-repair-{time.time_ns()}.bak')
                backup.write_bytes(raw)
                with path.open('r+b') as stream:
                    stream.truncate(valid_bytes)
                    stream.flush()
                    os.fsync(stream.fileno())
                break
            raise ValueError('corrupt complete conversion journal row')
        if (set(item) != {'binding_sha256', 'row', 'checksum'} or item['binding_sha256'] != binding
                or item['checksum'] != digest({'binding_sha256': binding, 'row': item['row']})
                or item['row'].get('row_index') != len(rows)):
            raise ValueError('conversion journal identity/checksum/order differs')
        if not line.endswith(b'\n'):
            # Valid JSON without a durable delimiter is not committed.
            backup = path.with_name(path.name+f'.before-repair-{time.time_ns()}.bak')
            backup.write_bytes(raw)
            with path.open('r+b') as stream:
                stream.truncate(valid_bytes)
                stream.flush()
                os.fsync(stream.fileno())
            break
        rows.append(item['row'])
        valid_bytes += len(line)
    return rows


def append_journal(path, row, binding):
    item = {'binding_sha256': binding, 'row': row}
    item['checksum'] = digest(item)
    with path.open('ab') as stream:
        stream.write(canonical(item)+b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def persist_provenance(output, inputs):
    folder = output / 'provenance'
    folder.mkdir(exist_ok=True)
    for name, data in inputs['raw'].items():
        path = folder / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError('existing provenance bytes differ from approved inputs')
        else:
            with path.open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())


def dependency_versions(np, sf, ffmpeg, ffprobe, require_decoders):
    versions = {'python': sys.version, 'numpy': np.__version__, 'soundfile': sf.__version__,
                'libsndfile': sf.__libsndfile_version__}
    if require_decoders:
        for name, command in (('ffmpeg', ffmpeg), ('ffprobe', ffprobe)):
            if not shutil.which(command):
                raise RuntimeError(f'{name} is unavailable; no environment changes performed')
            result = subprocess.run([command, '-version'], capture_output=True, check=True, timeout=20)
            versions[name] = result.stdout.decode(errors='replace').splitlines()[0]
    return versions


def write_manifest(output, rows, inputs, versions):
    data = b''.join(canonical(row)+b'\n' for row in rows)
    path = output / 'inputs.jsonl'
    if path.exists() and path.read_bytes() != data:
        raise ValueError('existing final inputs.jsonl differs')
    if not path.exists():
        temporary = path.with_name(path.name+'.partial')
        backup_partial(temporary)
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    manifest = {'format': 1, 'status': 'AUDIO_READY', 'subset': 'test-emo', 'rows': len(rows),
        'counts': dict(Counter(row['source'] for row in rows)), 'binding': inputs['binding'],
        'inputs_sha256': sha_bytes(data), 'dependencies_at_preparation': versions,
        'metadata_origin_verified': inputs['summary'].get('metadata_origin_verified', False),
        'sample_equivalence_to_original_release': 'NOT_PROVEN',
        'referenced_ravdess': sum(r['source'] == 'RAVDESS' for r in rows),
        'extracted_jl': sum(r['source'] == 'JL-Corpus' for r in rows),
        'converted_mead': sum(r['source'] == 'MEAD' for r in rows),
        'source_container_check': 'size/mtime before and after; selected encoded SHA when materialized',
        'audio_resampled': False, 'audio_downmixed': False, 'gpu_used': False, 'network_used': False,
        'source_relative_paths': True, 'prepared_relative_paths': True,
        'notes': ['RAVDESS still requires the source root; prepared JL/MEAD do not require Parquet/TAR for inference.',
                  'Model frontend must apply per-channel16k resampling then mono and native right padding.',
                  'AUDIO_READY is data preparation only; no checkpoint loading/generation/scoring was performed.']}
    manifest['seal_sha256'] = digest(manifest)
    atomic_json(output / 'manifest.json', manifest)
    return manifest


def verify(output, root, policy=POLICY):
    output, root = output.resolve(strict=True), root.resolve(strict=True)
    manifest = load_json_bytes((output / 'manifest.json').read_bytes())
    seal = manifest.pop('seal_sha256')
    if digest(manifest) != seal or manifest.get('status') != 'AUDIO_READY' or manifest.get('format') != 1:
        raise ValueError('final audio manifest seal/status differs')
    if manifest['binding']['policy'] != policy or manifest['binding']['code'] != code_identity():
        raise ValueError('final audio recipe/implementation differs')
    state = load_json_bytes((output / '.state.json').read_bytes())
    if state != {'binding': manifest['binding'], 'binding_sha256': digest(manifest['binding'])}:
        raise ValueError('final preparation state identity differs')
    # Use sealed provenance snapshots, not mutable original audit/metadata paths.
    provenance = output / 'provenance'
    for name, key in (('audit_summary.json', 'summary_sha256'), ('audit_records.jsonl', 'audit_records_sha256'),
                      ('test-emo.json', 'metadata_sha256')):
        if file_sha(provenance / name) != manifest['binding'][key]:
            raise ValueError(f'provenance changed: {name}')
    raw = (output / 'inputs.jsonl').read_bytes()
    if sha_bytes(raw) != manifest['inputs_sha256'] or not raw.endswith(b'\n'):
        raise ValueError('final input manifest content differs')
    rows = [load_json_bytes(line) for line in raw.splitlines()]
    audited = [load_json_bytes(line) for line in (provenance / 'audit_records.jsonl').read_bytes().splitlines()]
    metadata = load_json_bytes((provenance / 'test-emo.json').read_bytes())
    summary = load_json_bytes((provenance / 'audit_summary.json').read_bytes())
    if (len(rows) != policy['rows'] or len(audited) != len(rows) or len(metadata) != len(rows)
            or manifest['rows'] != len(rows) or manifest['counts'] != policy['counts']):
        raise ValueError('final input coverage/counts differ')
    np, sf = load_dependencies()
    for index, (row, record, meta) in enumerate(zip(rows, audited, metadata)):
        if row.get('row_index') != index or record.get('row_index') != index:
            raise ValueError('final input row order changed')
        record['_source_relative'] = saved_relative(record['locator']['path'], summary['root'])
        verify_row(row, record, meta, root, output, np, sf)
    return {'status': 'AUDIO_VERIFIED', 'rows': len(rows), 'counts': policy['counts'],
            'manifest_seal_sha256': seal, 'all_decoded_samples_equal_audit': True,
            'parquet_tar_read': False, 'ffmpeg_used': False, 'gpu_used': False}


def prepare(root, audit_dir, output, *, ffmpeg='ffmpeg', ffprobe='ffprobe', timeout=90, policy=POLICY):
    root, audit_dir = root.resolve(strict=True), audit_dir.resolve(strict=True)
    if output.is_symlink():
        raise ValueError('output root must not be a symlink')
    output = output.resolve()
    protected = [root / x for x in ('1', '2', '3')] + [audit_dir, Path(__file__).resolve().parents[2]]
    if (output == root or output in root.parents or any(output == p.resolve() or p.resolve() in output.parents
            or output in p.resolve().parents for p in protected)):
        raise ValueError('output overlaps original audio, audit, checkout or source root')
    inputs = validate_inputs(root, audit_dir, policy)
    binding = digest(inputs['binding'])
    if output.exists() and not (output / '.state.json').exists() and any(output.iterdir()):
        raise ValueError('nonempty output has no matching preparation state')
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with output_lock(output):
        state_path = output / '.state.json'
        expected_state = {'binding': inputs['binding'], 'binding_sha256': binding}
        if state_path.exists():
            if load_json_bytes(state_path.read_bytes()) != expected_state:
                raise ValueError('output belongs to another audit/metadata/recipe/source version')
        else:
            atomic_json(state_path, expected_state)
        persist_provenance(output, inputs)
        if (output / 'manifest.json').exists():
            result = verify(output, root, policy)
            return dict(result, status='AUDIO_READY', reused_completed_output=True,
                        newly_processed_rows=0, newly_materialized_audio_files=0)
        reader = None
        scratch = output / '.decode_scratch'
        if scratch.is_symlink():
            raise ValueError('decode scratch is a symlink')
        scratch.mkdir(exist_ok=True)
        backup_partial(scratch / 'current.m4a')
        rows, reused, created_files = [], 0, 0
        try:
            check_source_stats(root, inputs['tracked'])
            np, sf = load_dependencies()
            versions = dependency_versions(np, sf, ffmpeg, ffprobe, True)
            for key in ('ffmpeg', 'ffprobe'):
                if versions[key] != inputs['summary']['dependencies'][key]:
                    raise ValueError(f'{key} version differs from successful audit; use the same executable')
            journal = output / 'progress.jsonl'
            rows = load_journal(journal, binding)
            if len(rows) > len(inputs['records']):
                raise ValueError('conversion journal has extra rows')
            for row, record, meta in zip(rows, inputs['records'], inputs['metadata']):
                verify_row(row, record, meta, root, output, np, sf)
            reused = len(rows)
            emit('PREPARE_START', required_rows=policy['rows'], reused_rows=reused, output_dir=str(output))
            reader = SourceReader(root)
            for record, meta in zip(inputs['records'][reused:], inputs['metadata'][reused:]):
                row, created = materialize(record, meta, root, output, reader, scratch, np, sf, ffmpeg, ffprobe, timeout)
                created_files += int(created)
                append_journal(journal, row, binding)
                rows.append(row)
                if len(rows) % 50 == 0 or len(rows) == policy['rows']:
                    emit('PROGRESS', completed=len(rows), total=policy['rows'])
            check_source_stats(root, inputs['tracked'])
            if len(rows) != policy['rows'] or dict(Counter(r['source'] for r in rows)) != policy['counts']:
                raise ValueError('prepared audio coverage differs from full test-emo')
            manifest = write_manifest(output, rows, inputs, versions)
            verification = verify(output, root, policy)
            report = {'status': 'AUDIO_READY', 'rows': len(rows), 'counts': policy['counts'],
                'reused_rows': reused, 'newly_processed_rows': len(rows)-reused,
                'newly_materialized_audio_files': created_files,
                'referenced_ravdess': manifest['referenced_ravdess'],
                'extracted_jl': manifest['extracted_jl'], 'converted_mead': manifest['converted_mead'],
                'elapsed_seconds': round(time.monotonic()-started, 3), 'manifest_seal_sha256': manifest['seal_sha256'],
                'verification': verification, 'source_modified': False, 'model_loaded': False,
                'output_dir': str(output), 'next_action': 'both step3879 checkpoints can use this same sealed audio manifest'}
            atomic_json(output / 'prepare_report.json', report)
            return report
        except BaseException as exc:
            atomic_json(output / 'failure.json', {'status': 'FAILED', 'error': error_text(exc),
                'completed_rows': len(rows), 'binding_sha256': binding,
                'next_action': 'retain output and resolve error; rerun identical command to resume; never skip failed samples'})
            raise
        finally:
            if reader:
                reader.close()
            (scratch / 'current.m4a').unlink(missing_ok=True)
            if not any(scratch.iterdir()):
                scratch.rmdir()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', choices=['prepare', 'verify'], default='prepare')
    parser.add_argument('--root', type=Path, default=BASE)
    parser.add_argument('--audit-dir', type=Path, default=DEFAULT_AUDIT)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--ffprobe', default='ffprobe')
    parser.add_argument('--decode-timeout', type=int, default=90)
    parser.add_argument('--check-args', action='store_true', help='print paths and policy; no assets/imports/mutations')
    args = parser.parse_args(argv)
    if args.decode_timeout <= 0:
        parser.error('decode-timeout must be positive')
    if args.check_args:
        emit('ARGS', mode=args.mode, root=str(args.root), audit_dir=str(args.audit_dir),
             output_dir=str(args.output_dir), policy=POLICY, network_used=False, gpu_used=False)
        return 0
    try:
        if args.mode == 'verify':
            result = verify(args.output_dir, args.root)
        else:
            result = prepare(args.root, args.audit_dir, args.output_dir, ffmpeg=args.ffmpeg,
                             ffprobe=args.ffprobe, timeout=args.decode_timeout)
        emit('FINAL', **result)
        return 0
    except Exception as exc:
        emit('FAILED', error=error_text(exc), output_dir=str(args.output_dir))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
