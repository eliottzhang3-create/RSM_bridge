"""Original whole-prompt BPE boundary after the final appended cue colon."""
from samsone_stage1 import common


def describe(instance, prompt):
    text = instance._normalise_prompt(prompt)+' answer: '
    encoded = instance.model.text_model.tokenizer(text, return_offsets_mapping=True)
    ids = [instance._original_to_pruned_token_id[t] for t in encoded['input_ids']]
    actual = instance._tokenize(text)['input_ids'][0].cpu().tolist()
    boundary = len(text)-1
    offsets = encoded['offset_mapping']
    cut = sum(b <= boundary for a,b in offsets)
    if (ids != actual or not ids or 0 in ids or not text.endswith(' answer: ')
            or any(a < boundary < b for a,b in offsets)
            or not 0 < cut < len(ids) or len(ids)-cut != 1
            or offsets[cut:] != [(boundary,len(text))]
            or instance.model.text_model.tokenizer.decode(encoded['input_ids'][cut:], clean_up_tokenization_spaces=False) != ' '):
        raise ValueError('native whole-prompt final-colon/one-space boundary differs; no token changes allowed')
    width = 52+len(ids)
    if width+100 > instance.model.text_model.model.config.max_position_embeddings:
        raise ValueError('native prompt+100 exceeds model context; no truncation')
    return dict(policy='whole-native-prompt-final-colon-space-v1', audio_prefix_length=52,
        answer_prefix_length=52+cut, full_prompt_length=width, prompt_token_ids=ids, prompt_normalized=text,
        answer_prompt_tokens=1, gold_used=False, truncation=False)


def audit(instance, catalog):
    from samsone356m_adqa_eval.data import AdmissionError
    results, errors = [], []
    for row in catalog:
        try:
            results.append(dict(id=row['id'],row_index=row['row_index'],**describe(instance,row['prompt'])))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1,id=row['id'],error=str(exc)))
    if errors:
        raise AdmissionError('native_colon_space',errors)
    # The unmodified training reference uses the original padded-width1000 cap.
    if results[0]['full_prompt_length']+2 > 1000:
        raise ValueError('first prompt+two reference tokens exceeds original training decoder1000; no truncation')
    fingerprints=[dict(id=r['id'],prompt_normalized=r['prompt_normalized'],prompt_token_ids=r['prompt_token_ids']) for r in results]
    return dict(status='PASS',rows=len(results),native_prompt_sha256=common.sha(fingerprints),
        split_catalog_sha256=common.sha(results),prompt_width_min=min(r['full_prompt_length'] for r in results),
        prompt_width_max=max(r['full_prompt_length'] for r in results),question_options_split=False,
        answer_colon_space_split=True,gold_used=False,truncation=False,training_decoder_reference_width_limit=1000)
