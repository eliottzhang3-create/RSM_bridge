"""Consume the sealed OK manifest; existing merged data supplies audio paths only."""
from pathlib import Path
from audiomcq_cot3 import common as c
from samsone_ac_avqa_data_prepare.verify import verify_dataset as verify_audio_reference


def generation_seal(root):
    root = Path(root)
    value = c.read_json(root / 'manifest.seal.json')
    c.unseal(value)
    if value.get('status') not in ('FULL_PASS', 'COMPLETED_WITH_FAILURES'):
        raise ValueError('a fully completed sealed generation run is required')
    path = root / 'manifest.jsonl'
    expected = value.get('artifacts', {}).get('manifest.jsonl')
    if expected != dict(bytes=path.stat().st_size, sha256=c.file_sha(path)) or value.get('counts', {}).get('OK', 0) <= 0:
        raise ValueError('generated OK manifest changed or has no successful rows')
    return value


def verify_dataset(root, audio_reference_dir):
    from .contract import digest
    value = generation_seal(root)
    reference = verify_audio_reference(audio_reference_dir)
    return dict(rows=value['counts']['OK'], seal_sha256=digest(dict(
        generation_sha256=value['sha256'], manifest=value['artifacts']['manifest.jsonl'],
        audio_reference=reference['seal_sha256'])), generation=value, audio_reference=reference)


def audio_lookup(root):
    from mizar_s3_data_prepare.io_utils import iter_rows
    result = {}
    # S1 direct rows deduplicated against S2 still carry the authoritative
    # original audio_path in sealed provenance, even when train.jsonl only
    # retains the S2 envelope without that relative-path field.
    for entry in iter_rows(Path(root) / 'provenance.jsonl'):
        row = entry.get('candidate')
        if not row:
            continue
        raw = entry['original_metadata']
        path = raw.get('audio_path')
        if row.get('source') != 'audiomcq' or not isinstance(path, str) or not path:
            continue
        key = row['source_dataset'], path
        resolved = row['resolved_path']
        if key in result and result[key] != resolved:
            raise ValueError('conflicting exact original audio mapping: ' + repr(key))
        result[key] = resolved
    return result
