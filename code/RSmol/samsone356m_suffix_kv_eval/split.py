"""Locate the question boundary inside the unchanged whole native prompt."""
import json
import re
from samsone_stage1 import common


def describe(tokenizer, reverse_map, normalize, prompt, question):
    normalized = normalize(prompt) + ' answer: '
    q = normalize(str(question).strip()).strip()
    match = re.match(r'^\s*' + r'\s+'.join(re.escape(x) for x in q.split()) + r'(?=\s)', normalized)
    if not q or match is None:
        raise ValueError('cannot align question with the original normalized prompt')
    encoded = tokenizer(normalized, return_offsets_mapping=True)
    try:
        ids = [reverse_map[t] for t in encoded['input_ids']]
    except KeyError as exc:
        raise ValueError('native prompt contains a token outside the pruned vocabulary') from exc
    boundary = match.end()
    offsets = encoded['offset_mapping']
    if any(a < boundary < b for a, b in offsets):
        raise ValueError('BPE token crosses question/options boundary')
    cut = sum(b <= boundary for a, b in offsets)
    if not 0 < cut < len(ids):
        raise ValueError('both question and options/cue must be nonempty')
    # The unchanged training decoder is used for the first-sample +2-token
    # no-cache reference. Do not apply the training 500-token sample limit or
    # truncate benchmark inputs to make a probe pass.
    if 52 + len(ids) + 2 > 1000:
        raise ValueError('native prompt plus two reference tokens exceeds split decoder width1000; no truncation')
    return dict(policy='whole-native-prompt-offset-boundary-v1', question_tokens=cut,
                suffix_prompt_tokens=len(ids)-cut, prefix_length=52+cut,
                full_prompt_length=52+len(ids), prompt_token_ids=ids,
                prompt_normalized=normalized, boundary_character=boundary)


def for_instance(instance, prompt, question):
    result = describe(instance.model.text_model.tokenizer, instance._original_to_pruned_token_id,
                      instance._normalise_prompt, prompt, question)
    actual = instance._tokenize(result['prompt_normalized'])['input_ids'][0].cpu().tolist()
    if result['prompt_token_ids'] != actual:
        raise ValueError('split token IDs differ from original public native tokenization')
    return result


def audit_catalog(args, catalog):
    from transformers import AutoTokenizer
    common.vendor()
    from samsone.inference.models import Samsone356M
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_dir, local_files_only=True)
    mapping = json.loads((common.PACKAGE/'prune_map.json').read_text())
    reverse = {v: int(k) for k, v in mapping.items()}
    results = []
    for row in catalog:
        try:
            result = describe(tokenizer, reverse, Samsone356M._normalise_prompt, row['prompt'], row['question'])
        except Exception as exc:
            raise ValueError(f'question/options split failed at row{row["row_index"]}, id={row["id"]}: {exc}') from exc
        results.append(dict(id=row['id'], row_index=row['row_index'], **result))
    return dict(status='PASS', rows=len(results), full_prompt_max=max(r['full_prompt_length'] for r in results),
                split_catalog_sha256=common.sha(results), policy='whole-native-prompt-offset-boundary-v1',
                gold_used=False, truncation=False)
