"""Seal first, sample uniformly, retain exact native S2 first-letter boundaries."""
from collections import Counter
import json
from pathlib import Path
import random
from . import contract, io


def sample_indices(rows, count=contract.SAMPLES):
    if type(rows) is not int or rows < count:
        raise ValueError('training pool is smaller than the fixed calibration sample')
    return random.Random(contract.SEED).sample(range(rows), count)


def text_dataset(tokenizer):
    from .native_text import QATextDataset
    from .native_preprocessing import (TextPreprocessorPipeline, ToLowerCase,
        RemoveExcessiveWhitespace, RemoveNonLatin, RemoveRepeatedSpecialChars)
    clean = TextPreprocessorPipeline([ToLowerCase(), RemoveExcessiveWhitespace(),
                                     RemoveNonLatin(), RemoveRepeatedSpecialChars()])
    return QATextDataset([], [], tokenizer, str(contract.PACKAGE/'native_template.json'), clean,
        ' answer: ', str(contract.ROOT/'samsone_stage1/prune_map.json'))


def encode(row, tokenizer, original_to_pruned, dataset=None):
    from samsone_s2_data_prepare.schema import validate_s2
    validate_s2(row)
    dataset = text_dataset(tokenizer) if dataset is None else dataset
    dataset.prompts, dataset.responses = [row['input']], [row['answer']]
    native = dataset[0]
    if native.pre_audio_tokens or not native.post_audio_tokens or not any(native.response_mask):
        raise ValueError('invalid native S2 text sequence: ' + row['sample_key'])
    start = native.response_mask.index(1)
    post = native.post_audio_tokens
    if (native.response_mask != [0] * start + [1] * (len(post) - start)
            or post.count(0) != 1 or post[-1] != 0 or contract.OFFSET + len(post) > contract.MAX_TOKENS):
        raise ValueError('original complete answer/EOS/500-token contract differs')
    prompt = dataset.text_preprocessor(row['input']) + ' answer: '
    original = tokenizer.encode(prompt, add_special_tokens=True)
    if any(v not in original_to_pruned for v in original):
        raise ValueError('prompt contains unavailable pruned tokens')
    prompt_ids = [original_to_pruned[v] for v in original]
    if prompt_ids != post[:start] or not prompt.endswith(' answer: '):
        raise ValueError('calibration prompt differs from original teacher-forcing prefix')
    candidates = []
    for i, choice in enumerate(row['choices']):
        if not choice.strip():
            candidates.append(None)
            continue
        token = tokenizer.encode(chr(97+i), add_special_tokens=False)
        if len(token) != 1 or token[0] in tokenizer.all_special_ids or token[0] not in original_to_pruned:
            raise ValueError('bare option label is not a single retained ordinary token')
        candidates.append(original_to_pruned[token[0]])
    ids = [v for v in candidates if v is not None]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise ValueError('invalid candidate token inventory')
    norm = lambda value: ' '.join(value.split()).casefold()
    gold = [i for i, choice in enumerate(row['choices']) if choice.strip()
            and norm(choice) == norm(row['gold_choice'])]
    if row['gold_option_index'] not in gold or post[start] != candidates[row['gold_option_index']]:
        raise ValueError('first supervised token is not the explicit original gold letter')
    return dict(id=row['id'], sample_key=row['sample_key'], source_dataset=row['source_dataset'],
        metadata_sha256=io.digest(row), question=row['question'], choices=row['choices'],
        gold_slots=gold, candidate_token_ids=candidates, prompt_normalized=prompt,
        prompt_ids=prompt_ids, readout=contract.OFFSET+start-1,
        original_answer_ids=post[start:], original_total_tokens=contract.OFFSET+len(post),
        first_letter_token_id=post[start], option_count=len(ids))


def prepare(a, instance):
    from mizar_s3_data_prepare.io_utils import iter_rows
    from samsone_s2_data_prepare.prepare import verify_dataset, resolve_audio
    print(json.dumps(dict(event='CALIBRATION_INPUTS', stage='verify_training_seal_stat_only')), flush=True)
    dataset = verify_dataset(a.data_dir)
    indices = sample_indices(dataset['rows'])
    selected, wanted = {}, set(indices)
    path_map = io.read(a.data_dir / 'audio_path_map.json')
    stamps = {r['resolved_path']: r['stat'] for r in iter_rows(a.data_dir / 'audio_audit.jsonl')}
    count = 0
    native_text = text_dataset(instance.model.text_model.tokenizer)
    for source_index, row in enumerate(iter_rows(a.data_dir / 'train.json')):
        count += 1
        if source_index not in wanted:
            continue
        try:
            record = encode(row, instance.model.text_model.tokenizer, instance._original_to_pruned_token_id, native_text)
            path = str(resolve_audio(row, path_map))
            stamp = stamps[path]
            record.update(source_row_index=source_index, audio_path=io.canonical_path(path),
                          audio_stat={k: stamp[k] for k in ('bytes', 'mtime_ns')})
            selected[source_index] = record
            if len(selected) % 250 == 0:
                print(json.dumps(dict(event='CALIBRATION_TOKENIZED', samples=len(selected), target=contract.SAMPLES)), flush=True)
        except Exception as exc:
            raise ValueError(f'fixed sampled row {source_index}, {row.get("sample_key")}: {exc}; no replacement') from exc
    if count != dataset['rows'] or set(selected) != wanted:
        raise ValueError('fixed sample does not have complete source coverage')
    records = []
    for i, source_index in enumerate(indices):
        record = dict(selected[source_index], row_index=i)
        record['record_sha256'] = io.digest(record)
        records.append(record)
    value = dict(schema='s2_uniform1000_native_first_letter_inputs_v1',
        dataset_root=io.canonical_path(a.data_dir), dataset_seal=dataset['seal_sha256'],
        pool_rows=dataset['rows'], samples=contract.SAMPLES, seed=contract.SEED,
        selected_source_indices=indices, records=records,
        sample_source_counts=dict(Counter(r['source_dataset'] for r in records)),
        pool_source_counts=io.read(a.data_dir / 'dataset_report.json')['kept_by_source'],
        dataset_files=dataset['files'], audio_hash_verification=False,
        sampling='uniform_without_replacement_no_outcome_selection_draw_order',
        tokenizer_contract='exact_original_native_full_answer_prefix_and_gold_letter_verified')
    result = io.sealed(value)
    verify(result)
    print(json.dumps(dict(event='CALIBRATION_INPUTS_READY', pool_rows=count,
        samples=len(records), source_counts=value['sample_source_counts'])), flush=True)
    return result


def verify(manifest):
    io.verify_seal(manifest)
    records = manifest['records']
    if (manifest['samples'] != contract.SAMPLES or len(records) != contract.SAMPLES
            or manifest['seed'] != contract.SEED
            or manifest['selected_source_indices'] != sample_indices(manifest['pool_rows'])
            or len({r['id'] for r in records}) != len(records)
            or len({r['sample_key'] for r in records}) != len(records)):
        raise ValueError('sample identity/count/order differs from fixed random1000')
    for i, r in enumerate(records):
        if (r['row_index'] != i or r['source_row_index'] != manifest['selected_source_indices'][i]
                or r['record_sha256'] != io.digest({k: v for k, v in r.items() if k != 'record_sha256'})
                or r['readout'] != contract.OFFSET + len(r['prompt_ids']) - 1
                or not r['prompt_ids'] or r['original_answer_ids'][-1] != 0
                or r['original_answer_ids'][0] != r['first_letter_token_id']
                or r['original_total_tokens'] != contract.OFFSET + len(r['prompt_ids']) + len(r['original_answer_ids'])
                or r['original_total_tokens'] > contract.MAX_TOKENS):
            raise ValueError('native sample record boundary/seal differs')
        valid = [j for j, v in enumerate(r['candidate_token_ids']) if v is not None]
        ids = [r['candidate_token_ids'][j] for j in valid]
        if (len(valid) < 2 or r['option_count'] != len(valid) or len(ids) != len(set(ids))
                or any(type(v) is not int or not 0 <= v < contract.VOCAB for v in ids)
                or not r['gold_slots'] or len(set(r['gold_slots'])) != len(r['gold_slots'])
                or any(j not in valid for j in r['gold_slots'])
                or r['first_letter_token_id'] not in [r['candidate_token_ids'][j] for j in r['gold_slots']]):
            raise ValueError('candidate/gold inventory differs')
    if dict(Counter(r['source_dataset'] for r in records)) != manifest['sample_source_counts']:
        raise ValueError('sample source counts differ')
    return manifest


def verify_sources(manifest):
    """No audio content reads; metadata hashes and sampled path/size/mtime only."""
    root = Path(manifest['dataset_root'])
    if io.read(root / 'manifest.json')['seal_sha256'] != manifest['dataset_seal']:
        raise ValueError('training dataset seal changed')
    for name, stamp in manifest['dataset_files'].items():
        path = root / name
        if path.stat().st_size != stamp['bytes'] or io.file_sha(path) != stamp['sha256']:
            raise ValueError('training metadata artifact changed: ' + name)
    for r in manifest['records']:
        check_audio_stat(r)


def check_audio_stat(record):
    path = Path(record['audio_path'])
    stat = path.stat()
    if not path.is_file() or stat.st_size <= 0 or dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns) != record['audio_stat']:
        raise ValueError('sampled original audio missing/empty/changed: ' + str(path))
