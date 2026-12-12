"""Exact original label slots and teacher-forcing first-letter boundary."""
import json
from pathlib import Path
from samsone_s2_data_prepare.schema import validate_s2


def option_record(row, dataset, post, start):
    validate_s2(row)
    mapping = dataset.reverse_map
    tokenizer = dataset.tokenizer
    ids = []
    for slot, choice in enumerate(row['choices']):
        if not choice.strip():
            ids.append(-1)
            continue
        token = tokenizer.encode(chr(97 + slot), add_special_tokens=False)
        if len(token) != 1 or token[0] not in mapping or token[0] in tokenizer.all_special_ids:
            raise ValueError('option letter must be one retained ordinary token')
        ids.append(mapping[token[0]])
    valid = [i for i in ids if i >= 0]
    normalize = lambda text: ' '.join(text.split()).casefold()
    gold = [bool(c.strip()) and normalize(c) == normalize(row['gold_choice']) for c in row['choices']]
    prompt = dataset.text_preprocessor(row['input']) + ' answer: '
    prefix = [mapping[i] for i in tokenizer.encode(prompt, add_special_tokens=True)]
    if (len(valid) < 2 or len(set(valid)) != len(valid) or not gold[row['gold_option_index']]
            or post[start] != ids[row['gold_option_index']] or prefix != post[:start]
            or len(post) - start < 2):
        raise ValueError('native prefix/gold letter/full answer boundary differs: ' + row['sample_key'])
    return dict(option_token_ids=ids, gold_option_mask=gold, first_target_post=start,
                remaining_answer_tokens=len(post) - start - 1)
