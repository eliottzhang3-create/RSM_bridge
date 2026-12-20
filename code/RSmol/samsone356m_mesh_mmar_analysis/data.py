"""Metadata-only admission; exact native BPE offsets, no full audio scan."""
import collections
import re
from pathlib import Path
from . import config


def catalog(a):
    records = __import__('json').loads(a.metadata_json.read_text(encoding='utf-8'))
    if not isinstance(records, list) or len(records) != config.ROWS:
        raise ValueError('complete 1000-row MMAR metadata required')
    from samsone_stage1.dataset import helpers
    mmau, mmar = helpers()
    # Semantic metadata audit only: no audio stat/hash/decode and no scorer execution.
    ids_reference = [str(row.get('id','')).strip() for row in records]
    if mmau._canonical_sha256(sorted(ids_reference)) != mmar.MMAR_ID_SET_SHA256:
        raise ValueError('MMAR IDs differ from the official1000 release')
    core = mmau._canonical_sha256([{k:r.get(k) for k in mmar.MMAR_CORE_KEYS} for r in records])
    by_id = mmau._canonical_sha256([{k:r.get(k) for k in mmar.MMAR_CORE_KEYS}
        for r in sorted(records,key=lambda r:str(r['id']).strip())])
    rows, ids = [], set()
    for i, row in enumerate(records):
        choices, answer, question = row.get('choices'), row.get('answer'), row.get('question')
        key = str(row.get('id', ''))
        if (not key or key in ids or not isinstance(choices, list) or not 2 <= len(choices) <= 26
            or not all(isinstance(c, str) for c in choices) or sum(bool(c.strip()) for c in choices) < 2
            or not isinstance(answer, str) or not answer.strip() or not isinstance(question, str) or not question.strip()):
            raise ValueError('invalid MMAR row '+str(i))
        ids.add(key)
        relative = str(row['audio_path']).replace('\\', '/')
        relative_path = Path(relative)
        if relative_path.is_absolute() or '..' in relative_path.parts:
            raise ValueError('audio path must remain inside audio root')
        # Resolve using the established MMAR path rule; this is path arithmetic,
        # not file existence admission. Inference validates and hashes each file.
        audio_path = mmar.resolve_mmar_audio_path(a.audio_root, relative)
        try:
            portable = Path(audio_path).resolve().relative_to(a.audio_root.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError('MMAR audio escaped root') from exc
        gold = [j for j,c in enumerate(choices) if c.strip() and c.strip().lower() == answer.strip().lower()]
        rows.append(dict(row_index=i, id=key, question=question, choices=choices, answer=answer,
            gold_slot=gold[0] if len(gold) == 1 else None,
            gold_status='unique' if len(gold) == 1 else 'unmapped' if not gold else 'ambiguous',
            audio_relative=portable, official_record=row,
            prompt=mmau.build_fixed_order_prompt(question, choices)))
    groups = sorted({r['audio_relative'] for r in rows}, key=lambda p:(config.sha(p), p))
    if len(groups) < 5:
        raise ValueError('five distinct audio groups required for cross-fitting')
    folds = {key:i % 5 for i,key in enumerate(groups)}
    for row in rows:
        row['fold'] = folds[row['audio_relative']]
    audit = dict(rows=len(rows), metadata_sha256=config.file_sha(a.metadata_json),
        catalog_sha256=config.sha(rows), audio_content_audit='NOT_RUN_METADATA_ONLY',
        canonical_core_sha256=core, canonical_core_by_id_sha256=by_id,
        published_core_by_id_equal=by_id == mmar.MMAR_CORE_BY_ID_CANONICAL_SHA256,
        gold_status=dict(collections.Counter(r['gold_status'] for r in rows)),
        slot_counts=dict(collections.Counter(str(len(r['choices'])) for r in rows)),
        empty_slot_rows=sum(any(not c.strip() for c in r['choices']) for r in rows),
        folds=dict(collections.Counter(str(r['fold']) for r in rows)), audio_groups=len(groups))
    return rows, audit


def normalize_provenance(text, labels):
    chars, provenance = [], []
    for character, label in zip(text, labels):
        for lower in character.lower():
            if ord(lower) < 128:
                chars.append(lower); provenance.append(label)
    value = ''.join(chars)
    for pattern, replacement in ((r'\s{4,}', ' '), (r'-{3,}', '-'), (r'#{3,}', '#')):
        chunks, regions, cursor = [], [], 0
        for match in re.finditer(pattern, value):
            chunks.append(value[cursor:match.start()]); regions += provenance[cursor:match.start()]
            touched = set(provenance[match.start():match.end()])
            chunks.append(replacement); regions += [next(iter(touched)) if len(touched) == 1 else 'mixed']*len(replacement)
            cursor = match.end()
        chunks.append(value[cursor:]); regions += provenance[cursor:]
        value, provenance = ''.join(chunks), regions
    return value, provenance


def describe(instance, row):
    tokenizer, mapping = instance.model.text_model.tokenizer, instance._original_to_pruned_token_id
    chunks, provenance = [], []
    def add(value, region):
        chunks.append(value); provenance.extend([region]*len(value))
    add(row['question'].strip(), 'question')
    for j, choice in enumerate(row['choices']):
        add(' ', 'separator'); add(chr(97+j)+')', 'option_label')
        add(' ', 'separator'); add(choice.strip(), 'option_body')
    text = ''.join(chunks).strip(); provenance = provenance[:len(text)]
    if text != row['prompt']:
        raise ValueError('native fixed-order prompt builder differs')
    normalized, provenance = normalize_provenance(text, provenance)
    if normalized != instance._normalise_prompt(text):
        raise ValueError('native normalization differs from provenance normalization')
    normalized += ' answer: '; provenance += ['answer_cue']*len(' answer: ')
    encoded = tokenizer(normalized, add_special_tokens=True, return_offsets_mapping=True)
    ids = list(encoded['input_ids']); offsets = [list(p) for p in encoded['offset_mapping']]
    if not ids or any(i not in mapping or i in tokenizer.all_special_ids for i in ids):
        raise ValueError('unavailable/special prompt token; truncation forbidden')
    pruned = [mapping[i] for i in ids]
    if pruned != instance._tokenize(normalized)['input_ids'][0].cpu().tolist():
        raise ValueError('public native tokenize differs')
    regions = ['sep']+['audio']*50+['sep']
    for start,end in offsets:
        touched = {provenance[k] for k in range(start,end) if not normalized[k].isspace()}
        regions.append(next(iter(touched)) if len(touched) == 1 else 'mixed' if touched else 'separator')
    # Readout gets its own static profile; base_regions retain cue membership.
    base_regions = list(regions); regions[-1] = 'readout'
    candidate_ids, original_candidates = [], []
    for j in range(len(row['choices'])):
        token = tokenizer.encode(chr(97+j), add_special_tokens=False)
        if len(token) != 1 or token[0] not in mapping or token[0] in tokenizer.all_special_ids:
            raise ValueError('candidate is not one retained ordinary token')
        original_candidates.append(token[0]); candidate_ids.append(mapping[token[0]])
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError('candidate collision')
    if len(regions)+1 > instance.model.text_model.model.config.max_position_embeddings:
        raise ValueError('full prefix+one decision exceeds context; no truncation')
    tokens = ['<SEP>']+['<AUDIO_'+str(i)+'> ' for i in range(50)]+['<SEP>']
    tokens += [tokenizer.decode([i], skip_special_tokens=False) for i in ids]
    return dict(normalized=normalized, original_ids=ids, token_ids=pruned, offsets=offsets,
        regions=regions, base_regions=base_regions, token_text=tokens, candidate_ids=candidate_ids,
        original_candidate_ids=original_candidates, readout=len(regions)-1)


def prompts(instance, rows):
    values = [describe(instance, row) for row in rows]
    return values, config.sha(values)
