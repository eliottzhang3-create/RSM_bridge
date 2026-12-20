"""Read the already prepared sealed catalog; never read Parquet/TAR or repair data."""
from collections import Counter
from pathlib import Path, PurePosixPath
from . import config as c


def within(root, relative):
    p = PurePosixPath(relative)
    if not relative or p.is_absolute() or '..' in p.parts or '\\' in relative or ':' in relative:
        raise ValueError('unsafe relative audio path')
    root = Path(root).resolve(strict=True)
    path = root.joinpath(*p.parts).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('audio path escaped its declared root')
    return path


def audio_path(row, root, prepared):
    a = row['prepared_audio']
    if a['storage'] not in {'source_root', 'prepared_root'}:
        raise ValueError('unknown prepared audio storage')
    return within(root if a['storage'] == 'source_root' else prepared, a['path'])


def check_audio(row, root, prepared):
    path = audio_path(row, root, prepared)
    if c.identity(path) != {k: row['prepared_audio'][k] for k in ('bytes', 'sha256')}:
        raise ValueError('prepared encoded audio changed: '+row['utt_id'])
    return path


def prepare(args):
    import prepare_sdeval_test_emo_audio as prep
    result = prep.verify(args.prepared_dir, args.root)
    if result.get('status') != 'AUDIO_VERIFIED' or result.get('manifest_seal_sha256') != c.SEAL:
        raise ValueError('requires the approved AUDIO_VERIFIED seal')
    manifest = c.read_json(args.prepared_dir/'manifest.json')
    if manifest['binding']['metadata_sha256'] != c.METADATA_SHA:
        raise ValueError('test-emo metadata identity differs')
    rows = [__import__('json').loads(line) for line in (args.prepared_dir/'inputs.jsonl').read_text(encoding='utf-8').splitlines()]
    metadata = c.read_json(args.prepared_dir/'provenance/test-emo.json')
    if (len(rows) != c.ROWS or len({r['utt_id'] for r in rows}) != c.ROWS
            or dict(Counter(r['source'] for r in rows)) != c.COUNTS):
        raise ValueError('complete1289 unique ordered emotion rows required')
    for i, (row, meta) in enumerate(zip(rows, metadata)):
        if (row['row_index'] != i or row['utt_id'] != meta['utt_id']
                or row['metadata_record_sha256'] != c.sha(meta)
                or row['target'] != meta['target'] or row['transcript'] != meta['transcript']
                or row['info'] != meta['info']):
            raise ValueError('metadata order/content differs')
        if row['audited_audio']['duration_seconds'] > 30:
            raise ValueError('over30s audio forbidden')
    binding = dict(manifest_seal_sha256=c.SEAL, metadata_sha256=c.METADATA_SHA,
                   inputs_sha256=manifest['inputs_sha256'], rows=c.ROWS, counts=c.COUNTS,
                   metadata_origin_verified=False, sample_equivalence_to_original_release='NOT_PROVEN')
    return rows, binding
