"""Encoded payload resolver copied from Mizar; no fixed-length audio processing."""
import hashlib
import io
from pathlib import Path

from . import storage

def contained(root, relative):
    import re
    root = Path(root).resolve()
    raw = str(relative).replace('\\', '/')
    if Path(raw).is_absolute() or '..' in Path(raw).parts or re.match(r'^[A-Za-z]:',raw):
        raise ValueError('unsafe relative audio path')
    path = (root/raw).resolve()
    if not path.is_relative_to(root): raise ValueError('audio escapes root')
    return path

def mmau_helper():
    import sys
    from eureka_audio.common import ROOT
    if str(ROOT/'scripts') not in sys.path: sys.path.insert(0,str(ROOT/'scripts'))
    import evaluate_mmau_test_mini_5_10x2_5_mesh_mellow as helper
    return helper

def resolved(record):
    import numpy as np
    source, info = payload(record['audio_ref'])
    if isinstance(source,tuple):
        array = np.asarray(source[0],dtype=np.float32)
        if array.ndim != 1 or not array.size or not np.isfinite(array).all() or source[1] <= 0:
            raise ValueError('invalid embedded mono array')
        source = (array,int(source[1]))
        digest = hashlib.sha256(str(source[1]).encode()+array.tobytes()).hexdigest()
    else: digest = info['audio_source_sha256']
    return source,digest

def paths(record):
    import contextlib
    import tempfile
    @contextlib.contextmanager
    def manager():
        source,digest=resolved(record)
        if digest != record['audio_source_sha256']: raise ValueError('source audio changed since freeze')
        if isinstance(source,Path): yield source
        else:
            with tempfile.TemporaryDirectory(prefix='eureka_analysis_audio_') as tmp:
                path=Path(tmp)/'source.wav'
                if isinstance(source,tuple):
                    import soundfile as sf
                    sf.write(path,source[0],source[1],subtype='FLOAT')
                else: path.write_bytes(source.getvalue())
                yield path
    return manager()

def prepared(records):
    import contextlib
    @contextlib.contextmanager
    def manager():
        try:
            prepare_selected_rows(records)
            yield
        finally: clear_selected_rows()
    return manager()

_SELECTED_ROWS = {}


def prepare_selected_rows(records):
    """Stream each parquet once; keep only the selected audio payloads in RAM."""
    import pyarrow.parquet as pq
    wanted = {}
    for record in records:
        ref = record['audio_ref']
        if ref['kind'] == 'parquet':
            wanted.setdefault(ref['path'], set()).add(ref['row_index'])
    for path, indices in wanted.items():
        with pq.ParquetFile(path) as parquet:
            offset = 0
            for batch in parquet.iter_batches(batch_size=8, use_threads=False):
                if any(offset <= i < offset+batch.num_rows for i in indices):
                    for local, row in enumerate(batch.to_pylist()):
                        if offset+local in indices:
                            _SELECTED_ROWS[(path, offset+local)] = row
                offset += batch.num_rows
                if offset > max(indices):
                    break
        if any((path, i) not in _SELECTED_ROWS for i in indices):
            raise ValueError('selected audio rows missing from parquet')


def clear_selected_rows():
    _SELECTED_ROWS.clear()


def parquet_row(path, index):
    if (str(path), index) in _SELECTED_ROWS:
        return _SELECTED_ROWS[(str(path), index)]
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as parquet:
        start = 0
        for group in range(parquet.num_row_groups):
            count = parquet.metadata.row_group(group).num_rows
            if start <= index < start + count:
                return parquet.read_row_group(group, use_threads=False).slice(index-start, 1).to_pylist()[0]
            start += count
    raise IndexError(f'parquet row missing: {path}:{index}')


def payload(ref):
    if ref['kind'] == 'file':
        return Path(ref['path']), {'audio_source_sha256': storage.file_sha(ref['path']), 'decoder': 'soundfile_file'}
    row = parquet_row(ref['path'], ref['row_index'])
    if ref['format'] == 'mmau':
        helper = mmau_helper()
        identifier = helper.extract_row_id(row)[0]
        value = helper.extract_audio_payload(row)[0]
    else:
        identifier, value = str(row['id']), row['audio']
    if identifier != ref['expected_id']:
        raise ValueError('parquet row ID differs from frozen metadata')
    if isinstance(value, dict) and value.get('bytes') is not None:
        raw = bytes(value['bytes'])
        if not raw:
            raise ValueError('empty embedded audio')
        return io.BytesIO(raw), {'audio_source_sha256': hashlib.sha256(raw).hexdigest(),
                                 'decoder': 'soundfile_embedded_bytes'}
    if isinstance(value, dict) and value.get('array') is not None:
        rate = value.get('sampling_rate') or value.get('sample_rate')
        if not rate:
            raise ValueError('array audio lacks actual sampling rate')
        return (value['array'], int(rate)), {'decoder': 'embedded_array'}
    raw_path = value.get('path') if isinstance(value, dict) else value
    if not isinstance(raw_path, (str, Path)) or not str(raw_path):
        raise ValueError('audio payload has neither bytes, array nor path')
    path = Path(raw_path)
    if not path.is_absolute():
        path = contained(ref['base_dir'], str(path))
    return path, {'audio_source_sha256': storage.file_sha(path), 'decoder': 'soundfile_payload_path'}


