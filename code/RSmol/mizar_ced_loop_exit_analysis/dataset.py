"""All official rows and original slots; original CED input/audio construction."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import copy
import sys

from . import config, storage


def reference():
    scripts = str(config.ROOT / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import evaluate_mizar_s1_ced_benchmark
    return evaluate_mizar_s1_ced_benchmark


def paths(args, benchmark):
    root = args.mmau_dir if benchmark == 'mmau' else args.mmar_dir
    return SimpleNamespace(benchmark=benchmark, dataset_dir=root,
        metadata_json=(args.mmau_metadata or root/'mmau-test-mini.json') if benchmark == 'mmau'
                       else (args.mmar_metadata or root/'MMAR-meta.json'),
        evaluation_script=(args.mmau_scorer or root/'evaluation.py') if benchmark == 'mmau'
                           else (args.mmar_scorer or root/'code/evaluation.py'),
        parquet=args.mmau_parquet or args.mmau_dir/'test_mini.parquet',
        audio_root=(args.mmau_audio_root or root/'test-mini-audios') if benchmark == 'mmau'
                    else (args.mmar_audio_root or root/'mmar-audio'))


def group_mapping():
    mapping = storage.read_json(config.PACKAGE/'mmau_mapping.json')['groups']
    result = {name: group for group, item in mapping.items() for name in item['subcategories']}
    if len(result) != 27:
        raise ValueError('expected 27 MMAU subcategories')
    return result


def normalize(benchmark, row, row_index, official_index):
    choices = row.get('choices')
    identifier, question, answer = (row.get(key) for key in ('id', 'question', 'answer'))
    # The pinned MMAU release has one eight-option question (official row731).
    # Labels are positional a..z; never infer the count from MMAR's maximum6.
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 26
            or any(not isinstance(c, str) for c in choices)
            or any(not isinstance(x, str) or not x.strip() for x in (identifier, question, answer))):
        details = {'id': identifier, 'official_row_index': official_index,
            'choices_type': type(choices).__name__,
            'choice_count': len(choices) if isinstance(choices, list) else None,
            'choice_types': [type(c).__name__ for c in choices] if isinstance(choices, list) else None,
            'question_type': type(question).__name__, 'answer_type': type(answer).__name__,
            'empty_text_fields': [name for name, value in
                (('id', identifier), ('question', question), ('answer', answer))
                if isinstance(value, str) and not value.strip()]}
        raise ValueError(f'invalid {benchmark} record at {row_index}: {details}')
    valid = [bool(c.strip()) for c in choices]
    if sum(valid) < 2:
        raise ValueError('fewer than two valid original slots')
    # Do not strip label-looking text from official option bodies (e.g. F. Scott).
    matches = [i for i, c in enumerate(choices) if valid[i] and c.strip().lower() == answer.strip().lower()]
    exact = [i for i, c in enumerate(choices) if valid[i] and c == answer]
    if benchmark == 'mmau':
        gold = exact[0] if len(exact) == 1 else (matches[0] if matches else None)
        if gold is None:
            raise ValueError(f'MMAU GT has no choice match: {identifier}')
        subgroup = str(row.get('sub-category', ''))
        group = group_mapping()[subgroup]
    else:
        gold = matches[0] if len(matches) == 1 else None
        group, subgroup = str(row.get('category', '')), str(row.get('sub-category', ''))
    prompt = reference().mmau.build_fixed_order_prompt(question, choices).lower()
    return {'benchmark': benchmark, 'row_index': row_index, 'official_row_index': official_index,
        'id': identifier, 'key': f'{benchmark}:{identifier}', 'question': question,
        'choices': copy.deepcopy(choices), 'answer': answer, 'prompt': prompt,
        'choice_valid_mask': valid, 'gold_index': gold, 'gold_matching_indices': matches,
        'gold_mapping_status': 'MAPPED' if gold is not None else 'UNMAPPED_COUNT_INCORRECT',
        'group': group, 'sub_category': subgroup, 'task': str(row.get('task', '')),
        'difficulty': str(row.get('difficulty', '')), 'modality': str(row.get('modality', '')),
        'original_record': copy.deepcopy(row), 'original_record_sha256': storage.digest(row)}


def prepare(args):
    ref = reference()
    records, audits, files = {}, {}, {}
    for benchmark in ('mmau', 'mmar'):
        a = paths(args, benchmark)
        official, audit, _ = ref._metadata_records(a)
        if len(official) != 1000 or len({str(r['id']) for r in official}) != 1000:
            raise ValueError('expected exactly 1000 unique official IDs')
        by_id = {str(r['id']): (i, r) for i, r in enumerate(official)}
        for path in (a.metadata_json, a.evaluation_script):
            files[str(path)] = storage.file_identity(path)
        if benchmark == 'mmau':
            import pyarrow.parquet as pq
            files[str(a.parquet)] = storage.file_identity(a.parquet)
            with pq.ParquetFile(a.parquet) as parquet:
                if parquet.metadata.num_rows != 1000:
                    raise ValueError('MMAU parquet must have exactly 1000 rows')
                columns = [c for c in ('id', 'other_attributes', 'instruction', 'question', 'choices', 'answer',
                                       'response', 'output') if c in parquet.schema_arrow.names]
                rows = [r for batch in parquet.iter_batches(batch_size=64, columns=columns, use_threads=False)
                        for r in batch.to_pylist()]
            ids = [ref.mmau.extract_row_id(row)[0] for row in rows]
            if len(set(ids)) != 1000 or set(ids) != set(by_id):
                raise ValueError('MMAU parquet ID coverage differs from official metadata')
            normalized = []
            for i, (identifier, row) in enumerate(zip(ids, rows)):
                official_index, raw = by_id[identifier]
                if (not ref.mmau.choices_match_fixed_order(ref.mmau.extract_row_choices(row), raw['choices'])
                        or not ref.mmau.extract_row_question(row) or not ref.mmau.extract_row_answer(row)):
                    raise ValueError(f'MMAU parquet metadata mismatch at {i}: {identifier}')
                value = normalize(benchmark, raw, i, official_index)
                audio = a.audio_root / f'{identifier}.wav'
                value['audio_reference'] = ({'kind': 'file', 'path': str(audio)} if audio.is_file()
                    else {'kind': 'parquet', 'path': str(a.parquet), 'row_index': i})
                normalized.append(value)
        else:
            normalized = [normalize(benchmark, raw, i, i) for i, raw in enumerate(official)]
            for value in normalized:
                audio = ref.mmar.resolve_mmar_audio_path(a.audio_root, value['original_record']['audio_path'])
                value['audio_reference'] = {'kind': 'file', 'path': str(audio)}
        counts = Counter(r['group'] for r in normalized)
        if counts != Counter(config.GROUPS[benchmark]):
            raise ValueError(f'{benchmark} capability groups changed: {dict(counts)}')
        for i, value in enumerate(normalized):
            audio_path = value['audio_reference']['path']
            if audio_path not in files:
                files[audio_path] = storage.file_identity(audio_path)
            value['metadata_input_sha256'] = storage.digest(value)
            if i % 100 == 0:
                print(f'INPUT_AUDIT benchmark={benchmark} rows={i}/1000', flush=True)
        records[benchmark], audits[benchmark] = normalized, audit
    return {'records': records, 'audits': audits, 'files': list(files.values()),
            'dataset_sha256': storage.digest(records), 'group_counts': config.GROUPS,
            'option_layout_audit': {benchmark: option_layout(rows) for benchmark, rows in records.items()}}


def option_layout(records):
    return {'rows': len(records),
        'original_option_counts': dict(sorted(Counter(str(len(r['choices'])) for r in records).items())),
        'valid_option_counts': dict(sorted(Counter(str(sum(r['choice_valid_mask'])) for r in records).items())),
        'more_than_six_options': [{'id': r['id'], 'row_index': r['row_index'],
            'official_row_index': r['official_row_index'], 'option_count': len(r['choices'])}
            for r in records if len(r['choices']) > 6],
        'empty_slot_rows': sum(not all(r['choice_valid_mask']) for r in records),
        'unmapped_gold_rows': sum(r['gold_index'] is None for r in records)}


def candidate_tokens(tokenizer, count):
    if type(count) is not int or not 2 <= count <= 26:
        raise ValueError('expected 2..26 original option slots')
    letters = [chr(97+i) for i in range(count)]
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
    if (any(len(x) != 1 or x[0] in set(tokenizer.all_special_ids) for x in tokens)
            or len({x[0] for x in tokens}) != len(tokens)):
        raise ValueError('bare letters must be distinct ordinary single tokens')
    return letters, [x[0] for x in tokens]


def samples(args, benchmark, runtime, records, completed):
    ref = reference()
    a = paths(args, benchmark)
    if benchmark == 'mmau':
        index = {r['id']: r['original_record'] for r in records}
        decoder = ref.make_mmau_audio_decoder(runtime[6])
        seen = []
        for row_index, raw in ref.mmau.iter_parquet_rows(a.parquet, batch_size=8):
            identifier = ref.mmau.extract_row_id(raw)[0]
            if row_index >= len(records) or identifier != records[row_index]['id']:
                raise ValueError('MMAU traversal ID/order differs from frozen input')
            seen.append(identifier)
            if records[row_index]['key'] in completed:
                continue
            sample = ref.mmau._prepare_metadata_row(raw, metadata_index=index, dataset_dir=a.dataset_dir,
                prompt_builder=ref.mmau.build_fixed_order_prompt, audio_decoder=decoder,
                audio_root=a.audio_root, prefer_official_audio_file=True)
            yield records[row_index], sample
        if len(seen) != 1000 or len(set(seen)) != 1000:
            raise ValueError('MMAU stream did not traverse exactly 1000 unique rows')
    else:
        for record in records:
            if record['key'] not in completed:
                yield record, ref._prepare_mmar(record['original_record'], record['row_index'], a.audio_root)


def prefix(runtime, record, sample):
    import hashlib
    import torch
    model, tokenizer, device, text_encoder = runtime[:4]
    text_input = text_encoder.tokenize(record['prompt'], 256)
    ids = text_input['input_ids'].reshape(-1).tolist()
    mask = text_input['attention_mask'].reshape(-1).tolist()
    if len(ids) != 256 or len(mask) != 256:
        raise ValueError('native CED tokenizer must return 256 tokens')
    letters, token_ids = candidate_tokens(tokenizer, len(record['choices']))
    first, second = reference()._fixed20_pair(runtime, sample)
    if first.shape != (320000,) or second.shape != (320000,):
        raise ValueError('native fixed20 halves must each have 320000 samples')
    wave = torch.cat((first, second)).float().contiguous()
    if not bool(torch.isfinite(wave).all()):
        raise ValueError('nonfinite fixed20 waveform')
    with torch.inference_mode():
        result, _, _ = model.generate_prefix_inference({
            'audio1': first.unsqueeze(0).to(device), 'audio2': second.unsqueeze(0).to(device),
            'input': {key: value.to(device) for key, value in text_input.items()}})
    if tuple(result.shape) != (1, 383, 576) or result.dtype != torch.float32 or not bool(torch.isfinite(result).all()):
        raise ValueError('expected finite FP32 CED prefix [1,383,576]')
    full_ids = tokenizer.encode(record['prompt']+' <|endoftext|>', add_special_tokens=True)
    input_audit = {'prompt_token_ids': ids, 'prompt_attention_mask_audit_only': mask,
        'candidate_labels': letters, 'candidate_token_ids': token_ids,
        'waveform_sha256': hashlib.sha256(wave.cpu().numpy().tobytes()).hexdigest(),
        'prompt_original_token_count': len(full_ids), 'prompt_truncated': len(full_ids) > 256,
        'prompt_eot_retained': int(tokenizer.eos_token_id) in ids,
        'prompt_pad_tokens': mask.count(0), 'pad_token_id': int(tokenizer.pad_token_id),
        'audio_policy': config.PROTOCOL['audio'],
        'audio_payload_source': sample.get('audio_payload_source'),
        'prefix_sha256': hashlib.sha256(result.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
    comparison = {key: input_audit[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
    comparison['metadata_input_sha256'] = record['metadata_input_sha256']
    input_audit['comparison_input_sha256'] = storage.digest(comparison)
    return result, {**record, **input_audit}
