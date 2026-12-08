"""Derive reviewable findings from the completed read-only real-corpus audit."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
report = json.loads((HERE / 'report.json').read_text(encoding='utf-8'))
encoded = json.loads((HERE / 'encoded_audio_catalog.json').read_text(encoding='utf-8'))
decoded = json.loads((HERE / 'decoded_audio_details.json').read_text(encoding='utf-8'))
assert report['metadata']['rows'] == len(encoded) == len(decoded) == 3000
assert report['production_source_unchanged'] and report['metadata_unchanged']
assert report['audio_decode']['passed'] == 3000 and not report['audio_decode']['errors']
assert all(x['status'] == 'PASS' for x in report['text']['runtime_audit_inputs'].values())
assert len({x['native_prompt_sha256'] for x in report['text']['runtime_audit_inputs'].values()}) == 1
assert [r['id'] for r in encoded] == [r['id'] for r in decoded]
assert report['metadata_sha256'] == hashlib.sha256(
    (Path(report['dataset_root']) / 'eval.jsonl').read_bytes()).hexdigest()

groups = defaultdict(list)
for row in encoded:
    groups[row['audio_source_sha256']].append(row['id'])
duplicate_content = [ids for ids in groups.values() if len(ids) > 1]
score = report['scoring']
gold_failures = [row for row in score['failures'] if row['kind'] == 'gold_text']
normalization_risks = [row for row in score['native_normalized_gold_failures']
                      if 'gold' in row and any(ord(c) > 127 for c in row['gold'])]
assert len(normalization_risks) == 50
assert not report['text']['newly_collapsed_choices']
details = dict(
    status='AUDIT_COMPLETE_EVALUATOR_NEEDS_CHANGES',
    metadata_sha256=report['metadata_sha256'],
    metadata_rows=3000, current_admission_failure_rows=report['metadata']['current_validate_record_failures'],
    repeated_choice_rows=report['metadata']['duplicate_choice_rows'],
    repeated_gold_rows=report['metadata']['duplicate_gold_rows'],
    gold_text_parser_failures=gold_failures,
    native_normalization_scoring_risk_rows=50,
    native_normalization_scoring_risk_ids=[r['id'] for r in normalization_risks],
    prompt_normalization_new_choice_collisions=0,
    full_audio_preprocessing_passed=3000,
    actual_audio_formats=report['audio_decode']['formats'],
    encoded_unique_content_hashes=len(groups),
    duplicate_encoded_content_groups=len(duplicate_content),
    duplicate_encoded_content_ids=duplicate_content,
    duplicate_content_policy='Diagnostic only: retain all3000 original questions and paths',
    header_length_diagnostics=len(report['audio_decode']['header_or_rounding_diagnostics']),
    header_diagnostics_by_format=dict(Counter(r['format'] for r in
        report['audio_decode']['header_or_rounding_diagnostics'])),
    text_admission_all_three_models='PASS_ON_PARAMETER_FREE_NATIVE_TOKENIZER_SHELL',
    model_weights_loaded=False, inference_run=False, gpu_run=False, remote_submission=False,
    production_source_unchanged=True, local_dataset_unchanged=True,
    limitations='Local installed decoder/resampler tested; remote environment, actual checkpoints, Whisper encoder, generation and GPU memory/performance not run',
    next_changes_proposed_only=[
        'Preserve empty physical option slots and original labels; allow >=2 valid nonempty choices; an empty selected slot must be INVALID rather than an exception.',
        'Aggregate all admission errors over the full corpus before any GPU submission.',
        'Define candidate-text precedence for literal musical note names and explicit option-label syntax; keep parsing gold-blind.',
        'Version the parser policy and consider an unambiguous native-normalized alias-to-original-choice mapping for Unicode choices; keep raw choices/GT and generation unchanged.',
        'Revalidate all3000 real rows, blank/duplicate/note/Unicode cases and common three-model prompt identity before resubmission.',
    ])
(HERE / 'findings.json').write_text(json.dumps(details, ensure_ascii=False, indent=2,
    allow_nan=False) + '\n', encoding='utf-8', newline='\n')
print(json.dumps({k: v for k, v in details.items() if k in (
    'status', 'metadata_rows', 'repeated_choice_rows', 'repeated_gold_rows',
    'native_normalization_scoring_risk_rows', 'full_audio_preprocessing_passed',
    'encoded_unique_content_hashes', 'duplicate_encoded_content_groups', 'production_source_unchanged')}))
