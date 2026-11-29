"""First physical MMAU rows / first metadata MMAR rows, with native audio decode."""
from __future__ import annotations

import contextlib
import hashlib
import itertools
from pathlib import Path
import sys
import tempfile

from . import common


def helpers():
    scripts = common.ROOT/'scripts'
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import evaluate_mmau_test_mini_5_10x2_5_mesh_mellow as mmau
    import evaluate_mmar_5_10x2_5_mesh_mellow as mmar
    return mmau, mmar


def audio_source(payload, *, base_dir):
    """Resolve bytes/path only; never run the old 32k/fixed20 decoder."""
    mmau, _ = helpers()
    if isinstance(payload, dict):
        if payload.get('bytes') is not None:
            data = bytes(payload['bytes'])
            if not data:
                raise ValueError('empty encoded audio bytes')
            return {'bytes': data}, {'audio_source_kind': 'embedded_encoded_bytes',
                                     'audio_source_sha256': hashlib.sha256(data).hexdigest()}
        if payload.get('path'):
            payload = payload['path']
        else:
            raise ValueError('native TorchCodec input needs an encoded audio file/bytes, not a predecoded array')
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return audio_source({'bytes': payload}, base_dir=base_dir)
    if not isinstance(payload, (str, Path)):
        raise ValueError(f'unsupported native encoded audio payload: {type(payload).__name__}')
    path = mmau._resolve_audio_path(str(payload), Path(base_dir))
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f'audio missing/empty: {path}')
    return {'path': str(path)}, {'audio_source_kind': 'file', 'audio_path': str(path),
                                'audio_source_sha256': common.file_sha(path)}


def select(args):
    mmau, mmar = helpers()
    if args.benchmark == 'mmau':
        records = mmau.load_official_records(args.metadata_json)
        index = mmau.build_metadata_index(records)
        if len(records) != 1000 or len(index) != 1000:
            raise ValueError('expected 1000 unique MMAU metadata IDs')
        import pyarrow.parquet as pq
        if pq.ParquetFile(args.parquet).metadata.num_rows != 1000:
            raise ValueError('expected complete 1000-row MMAU test-mini parquet')
        result = []
        for row_index, row in itertools.islice(mmau.iter_parquet_rows(args.parquet, batch_size=1), args.samples):
            sample = mmau._prepare_metadata_row(
                row, metadata_index=index, dataset_dir=args.dataset_dir,
                audio_root=args.audio_root, prefer_official_audio_file=True,
                prompt_builder=mmau.build_fixed_order_prompt, audio_decoder=audio_source)
            sample['audio'] = sample.pop('waveform')
            sample.update(row_index=row_index)
            sample.pop('audio2_reused', None)
            result.append(sample)
    else:
        records = mmar.load_mmar_records(args.metadata_json)
        if len(records) != 1000 or len({str(r['id']) for r in records}) != 1000:
            raise ValueError('expected 1000 unique MMAR metadata IDs')
        result = []
        for row_index, record in enumerate(records[:args.samples]):
            path = mmar.resolve_mmar_audio_path(args.audio_root, record['audio_path'])
            audio, info = audio_source(path, base_dir=args.audio_root)
            choices = list(record['choices'])  # preserve empty slots and original order
            result.append(dict(id=str(record['id']), row_index=row_index,
                               question=str(record['question']), choices=choices,
                               answer=str(record['answer']), official_record=record,
                               prompt=mmau.build_fixed_order_prompt(str(record['question']), choices),
                               audio=audio, **info))
    if len(result) != args.samples or [s['row_index'] for s in result] != list(range(args.samples)):
        raise ValueError('stage-one selection did not preserve the exact first rows')
    if len({s['id'] for s in result}) != len(result):
        raise ValueError('duplicate selected IDs')
    return result


@contextlib.contextmanager
def paths(sample):
    source = sample['audio']
    if 'path' in source:
        yield [Path(source['path'])]
    else:
        # Preserve encoded bytes; all decoding/resampling remains TorchCodec's.
        with tempfile.TemporaryDirectory(prefix='samsone_audio_') as temp:
            path = Path(temp)/'embedded.audio'
            path.write_bytes(source['bytes'])
            yield [path]


def identity(samples):
    return common.sha([dict(id=s['id'], row_index=s['row_index'], prompt=s['prompt'],
                            source_sha256=s['audio_source_sha256'],
                            official_record=s['official_record']) for s in samples])
