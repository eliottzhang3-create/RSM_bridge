"""Read the complete3000 JSONL records, preserve order and encoded audio identity."""
import json
from pathlib import Path, PurePosixPath
from samsone_stage1 import common
from .registry import ROWS

SOURCE = dict(dataset='Harland/ADQA-Bench', split='eval', expected_rows=ROWS,
              readme='https://huggingface.co/datasets/Harland/ADQA-Bench/blob/main/README.md',
              task='https://dcase.community/challenge2026/task-audio-dependent-question-answering')


def normalized(text):
    return ' '.join(text.strip().casefold().split())


class AdmissionError(ValueError):
    """Keep every row diagnostic available to submission/evaluation reports."""
    def __init__(self, phase, errors):
        self.phase, self.errors = phase, errors
        preview = '; '.join(f'line{e.get("line", "?")} id={e.get("id")}: {e["error"]}'
                            for e in errors[:5])
        super().__init__(f'ADQA {phase} admission: {len(errors)} error(s); {preview}; '
                         'all diagnostics saved in admission_errors; no rows filtered')


def choice_values(choices):
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 5
            or any(not isinstance(x, str) for x in choices)):
        raise ValueError('multi_choice must have2..5 original string slots')
    values = [normalized(x) for x in choices]
    if sum(bool(x) for x in values) < 2:
        raise ValueError('multi_choice requires at least2 nonempty original slots')
    return values


def validate_record(row):
    if not isinstance(row, dict):
        raise ValueError('each JSONL line must be an object')
    for key in ('id', 'audio_path', 'question_text', 'answer'):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f'nonempty string field required: {key}')
    values = choice_values(row.get('multi_choice'))
    if normalized(row['answer']) not in values:
        raise ValueError('ground-truth answer must match at least one listed choice text')
    path = PurePosixPath(row['audio_path'])
    if path.is_absolute() or '..' in path.parts or '\\' in row['audio_path'] or ':' in row['audio_path']:
        raise ValueError('audio_path must be a safe relative POSIX path below DATASET_DIR')


def load(args):
    before = common.file_sha(args.metadata_json)
    records, ids, errors, line_count = [], set(), [], 0
    with args.metadata_json.open('r', encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            line_count = line_number
            try:
                row = json.loads(line)
            except Exception as exc:
                errors.append(dict(line=line_number, id=None, error=str(exc)))
                continue
            row_id = row.get('id') if isinstance(row, dict) else None
            try:
                validate_record(row)
                # Reject nonfinite values in optional metadata too.
                json.dumps(row, allow_nan=False)
                records.append(row)
            except Exception as exc:
                errors.append(dict(line=line_number, id=row_id, error=str(exc)))
            if isinstance(row_id, str):
                if row_id in ids:
                    errors.append(dict(line=line_number, id=row_id, error='duplicate question ID'))
                ids.add(row_id)
    if line_count != ROWS:
        errors.append(dict(line=None, id=None,
            error=f'complete ADQA eval requires{ROWS} records; found{line_count}; no filtering/subsampling'))
    if common.file_sha(args.metadata_json) != before:
        errors.append(dict(line=None, id=None, error='ADQA metadata changed while reading'))
    if errors:
        raise AdmissionError('metadata', errors)
    return records, before


def audio_path(args, row):
    root = args.dataset_dir.resolve()
    path = (root/row['audio_path']).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f'ADQA audio missing/empty/outside dataset: {row["id"]}: {path}')
    return path


def _sample(args, row, index, prompt_builder):
    path = audio_path(args, row)
    before = path.stat()
    sha = common.file_sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'ADQA audio changed during fingerprint: {row["id"]}')
    return dict(id=row['id'], row_index=index, question=row['question_text'],
        choices=list(row['multi_choice']), answer=row['answer'], official_record=row,
        prompt=prompt_builder(row['question_text'], row['multi_choice']),
        # Persist dataset-relative identity, not mount-specific resolve aliases.
        audio={'path':str(path)}, audio_source_kind='file', audio_path=row['audio_path'], audio_bytes=after.st_size,
        audio_source_sha256=sha)


def iterate(args, records):
    from samsone_stage1.dataset import helpers
    mmau, _ = helpers()
    for index, row in enumerate(records):
        yield _sample(args, row, index, mmau.build_fixed_order_prompt)


def describe(sample):
    return {k:v for k,v in sample.items() if k != 'audio'}


def prepare(args):
    records, sha = load(args)
    print('[adqa] fingerprinting3000 encoded audio files; no audio decoding', flush=True)
    from samsone_stage1.dataset import helpers
    mmau, _ = helpers()
    catalog, errors = [], []
    for index, row in enumerate(records):
        try:
            catalog.append(describe(_sample(args, row, index, mmau.build_fixed_order_prompt)))
        except Exception as exc:
            errors.append(dict(line=index+1, id=row['id'], error=str(exc)))
        if (index+1) % 500 == 0:
            print(f'[adqa] catalog {len(catalog)}/{ROWS}', flush=True)
    if errors:
        raise AdmissionError('audio', errors)
    if len(catalog) != ROWS or common.file_sha(args.metadata_json) != sha:
        raise ValueError('ADQA coverage or metadata changed during preparation')
    histogram = {str(n):sum(len(r['multi_choice']) == n for r in records) for n in range(2, 6)}
    duplicates, empty_slots = [], []
    for i, row in enumerate(records):
        groups = {}
        for index, choice in enumerate(row['multi_choice']):
            groups.setdefault(normalized(choice), []).append(index)
        repeated = [dict(normalized_text=text, choice_indices=indices)
                    for text, indices in groups.items() if len(indices) > 1]
        if repeated:
            duplicates.append(dict(row_index=i, id=row['id'], groups=repeated))
        blanks = [index for index, choice in enumerate(row['multi_choice']) if not normalized(choice)]
        if blanks:
            empty_slots.append(dict(row_index=i, id=row['id'], choice_indices=blanks))
    print(f'[adqa] duplicate-choice rows retained: {len(duplicates)}; no option removal/reordering', flush=True)
    return records, dict(status='PASS', source=SOURCE, rows=ROWS, metadata_sha256=sha,
        catalog_sha256=common.sha(catalog), choice_count_histogram=histogram,
        duplicate_choice_rows=len(duplicates), duplicate_choice_audit=duplicates,
        empty_choice_rows=len(empty_slots), empty_choice_audit=empty_slots,
        unique_audio_paths=len({r['audio_path'] for r in records}),
        audio_decoded=False, audio_identity='encoded content SHA256', order='JSONL physical row order'), catalog
