"""Exact native tokenization offsets; disjoint regions plus decision overlay."""
from . import config


def prompt_spans(record):
    question = record['question'].strip().lower()
    pieces = [question]
    spans = [(0, len(question), 'question', -1)]
    for index, choice in enumerate(record['choices']):
        pieces.append(' ')
        start = sum(map(len, pieces))
        text = f'{chr(97+index)}) {choice.strip()}'.lower()
        pieces.append(text)
        spans.append((start, start+len(text), 'options', index))
    prompt = ''.join(pieces).strip()
    if prompt != record['prompt']:
        raise ValueError('Question/Options spans do not reconstruct exact original CED prompt')
    return prompt, [(a, min(b, len(prompt)), group, slot) for a, b, group, slot in spans]


def build(tokenizer, record, native_ids, native_mask):
    import numpy as np
    if not getattr(tokenizer, 'is_fast', False):
        raise ValueError('native fast tokenizer with offsets is required; no guessed option boundaries')
    prompt, spans = prompt_spans(record)
    text = prompt+' <|endoftext|>'
    encoded = tokenizer.encode_plus(text=text, add_special_tokens=True, max_length=256,
        padding='max_length', truncation=True, return_offsets_mapping=True)
    if list(encoded['input_ids']) != list(native_ids) or list(encoded['attention_mask']) != list(native_mask):
        raise ValueError('offset tokenizer changed native CED input IDs or visible-padding audit mask')
    names = {name: i for i, name in enumerate(config.REGIONS)}
    labels = np.full(383, names['special'], dtype=np.int16)
    labels[:126], labels[126] = names['audio'], names['sep']
    slots = np.full(383, -1, dtype=np.int16)
    for i, ((start, end), tid, valid) in enumerate(zip(encoded['offset_mapping'], native_ids, native_mask), 127):
        if not valid:
            labels[i] = names['padding']
        elif int(tid) == int(tokenizer.eos_token_id):
            labels[i] = names['eos']
        elif end <= start:
            labels[i] = names['special']
        else:
            covered = {position for position in range(start, end) if not text[position].isspace()}
            matches = [(group, slot) for a, b, group, slot in spans
                       if any(a <= position < b for position in covered)]
            if len(matches) == 1:
                group, slot = matches[0]
                labels[i], slots[i] = names[group], slot
            else:
                labels[i] = names['boundary']
    masks = np.stack([labels == names[name] for name in config.REGIONS])
    masks[names['decision']] = False
    masks[names['decision'], 382] = True
    if not np.all(masks[:-1].sum(axis=0) == 1):
        raise ValueError('disjoint native regions do not cover all383 positions')
    return {'region_labels': labels, 'region_masks': masks, 'option_slot_indices': slots,
            'prompt_offsets': np.asarray(encoded['offset_mapping'], dtype=np.int32)}, {
        'names': list(config.REGIONS), 'counts': dict(zip(config.REGIONS, map(int, masks.sum(axis=1)))),
        'decision_underlying_region': config.REGIONS[int(labels[382])],
        'original_prompt_tokens': record['prompt_original_token_count'],
        'prompt_truncated': record['prompt_truncated'],
        'eos_retained': bool((labels == names['eos']).any()),
        'boundary_policy': config.PROTOCOL['boundary_tokens']}
