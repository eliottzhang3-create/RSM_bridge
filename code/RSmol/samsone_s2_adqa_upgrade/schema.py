"""Versioned variable-choice metadata; never impersonate the released S2 format."""
from pathlib import Path, PurePosixPath
import re

BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
FORMAT = 'samsone_s2_adqa1000_replace_avqa_v3'
ADQA_SCHEMA = 'adqa_direct_original_slots_v1'
COUNT = 1000
ADQA_ROWS = 3000
FILES = ('train.json', 'selection.jsonl', 'audio_path_map.json', 'audio_audit.jsonl',
         'resolved_paths.tsv', 'replacement_pairs.jsonl', 'avqa_candidate_pool.jsonl',
         'adqa_selected.jsonl', 'adqa_reference_remaining.jsonl', 'dataset_report.json')
POLICY = dict(
    replacement_count=COUNT, adqa_source_rows=ADQA_ROWS,
    sampling='independent SHA256(seed,stream,stable_id) ranking without replacement; tie by stable_id',
    pairing='sort selected source row indices independently; replace AVQA positions in place',
    avqa='Both only when labels exist; all retained AVQA only when no labels exist in either source',
    partial_labels='unknown excluded from labelled pool; contradictory labels or insufficient pool fail',
    metadata='StrongAC and unselected AVQA objects and row positions unchanged',
    adqa='all 3000 rows eligible; preserve original 2..5 slots, blanks, duplicates and Unicode',
    target='letter_rparen_original_answer_text; exact gold matches preferred, else casefold whitespace; first matching slot represents all equivalent gold slots',
    audio='inherit retained old stat audits; stat only selected ADQA; never open audio contents',
    decode_status='NOT_CHECKED', audio_content_read=False, waveform_processing='NOT_RUN',
    evaluation='ADQA full set reference only; explicitly identify 1000 training and 2000 nonselected rows',
    training='new format requires separate training-loader integration; no existing training changed')


def normalized(text):
    return ' '.join(text.casefold().split())


def canonical_location(path):
    """Normalize only the documented home mount alias, never basename or text."""
    value = str(path)
    alias = '/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
    if value == alias or value.startswith(alias + '/'):
        return BASE + value[len(alias):]
    return value


def validate_adqa(row):
    if not isinstance(row, dict):
        raise ValueError('ADQA record must be an object')
    for key in ('id', 'audio_path', 'question_text', 'answer'):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f'ADQA requires nonempty string {key}')
    choices = row.get('multi_choice')
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 5
            or any(not isinstance(x, str) for x in choices)
            or sum(bool(normalized(x)) for x in choices) < 2):
        raise ValueError('ADQA requires 2..5 original slots and at least two nonempty slots')
    relative = PurePosixPath(row['audio_path'])
    if (relative.is_absolute() or '..' in relative.parts or not relative.parts
            or '\\' in row['audio_path'] or ':' in row['audio_path']):
        raise ValueError('ADQA audio_path must be a safe dataset-relative POSIX path')
    gold = [i for i, x in enumerate(choices) if normalized(x) == normalized(row['answer'])]
    if not gold:
        raise ValueError('ADQA answer does not match any original option')
    exact = [i for i, x in enumerate(choices) if x == row['answer']]
    return gold, (exact or gold)[0]


def adapt_adqa(row, index, root, digest):
    gold, representative = validate_adqa(row)
    choices = list(row['multi_choice'])
    key = 'adqa_eval_' + row['id']
    return dict(schema_version=ADQA_SCHEMA, sample_key=key, id=key, source='adqa',
                source_dataset='ADQA', source_sample_key=row['id'], source_row_index=index,
                question=row['question_text'], choices=choices,
                input=row['question_text'] + ' ' + ' '.join(f'{chr(97+i)}) {x}' for i, x in enumerate(choices)),
                answer=f'{chr(97+representative)}) {row["answer"]}',
                gold_choice=row['answer'], gold_option_index=representative,
                gold_option_indices=gold, gold_letter=chr(97+representative),
                option_valid_mask=[bool(normalized(x)) for x in choices],
                prompt_contract='alignkd_direct_mcq_original_slots_v1',
                target_format='lowercase_letter_rparen_original_answer_text',
                filepath1=canonical_location(Path(root) / row['audio_path']), filepath2='',
                original_metadata=row, source_record_sha256=digest(row))


def annotation_id(row):
    match = re.fullmatch(r'avqa_train_(\d+)', row['source_sample_key'])
    if not match:
        raise ValueError(f'invalid retained AVQA original ID: {row["sample_key"]}')
    return int(match[1])
