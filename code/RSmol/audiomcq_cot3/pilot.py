"""Durable twenty-row pilot with raw outputs, minimal validation and CPU token caps."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import os
import traceback

from . import audit, common as c, environment, prompt
from .samsone_text import SamsoneText

REMOVED_SENTENCE_POLICY = 'informational string only; no source suffix or step-text matching'


def parse_result(text, cot):
    # `cot` stays in the call signature for existing callers. The removed-sentence
    # field is informational: punctuation, wording and placement are not gates.
    result = c.parse_json(text)
    if not isinstance(result, dict) or set(result) != {'removed_final_sentence', 'steps'}:
        raise ValueError('output must have exactly removed_final_sentence and steps')
    removed = result['removed_final_sentence']
    if not isinstance(removed, str):
        raise ValueError('removed_final_sentence must be a string')
    steps = result['steps']
    if not isinstance(steps, list) or len(steps) != 3:
        raise ValueError('exactly three steps are required')
    for stage, step in zip(c.STAGES, steps):
        if (not isinstance(step, dict) or set(step) != {'stage', 'text'} or step['stage'] != stage or
                not isinstance(step['text'], str) or not step['text'].strip()):
            raise ValueError('invalid or empty step: ' + stage)
    return result


def load_journal(path, entries):
    if not path.exists():
        return []
    allowed = {e['sample_key']: e for e in entries}
    records, keys, complete_bytes = [], set(), 0
    with path.open('rb') as stream:
        while True:
            line = stream.readline()
            if not line:
                break
            if not line.endswith(b'\n'):
                # Back up the exact interrupted tail before touching the journal.
                name = path.name + '.partial-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                backup = path.with_name(name)
                with backup.open('xb') as target:
                    target.write(line)
                    target.flush()
                    os.fsync(target.fileno())
                break
            record = c.parse_json(line.decode('utf-8'))
            c.unseal(record)
            key = record.get('source', {}).get('sample_key')
            if key not in allowed or key in keys or record['source'] != allowed[key]:
                raise ValueError('journal has an unknown/duplicate/mismatched sample')
            if record.get('status') not in ('OK', 'FAILED'):
                raise ValueError('journal has an invalid terminal status')
            records.append(record)
            keys.add(key)
            complete_bytes += len(line)
    if path.stat().st_size != complete_bytes:
        with path.open('r+b') as stream:
            stream.truncate(complete_bytes)
            stream.flush()
            os.fsync(stream.fileno())
    return records


def summarize(folder, records, entries, tokenizer):
    ordered = {r['source']['sample_key']: r for r in records}
    lines, preview = [], ['# AudioMCQ three-step pilot (20 rows)', '',
                          'Program checks cover structure and lengths. Semantic fidelity still needs review.', '']
    truncation, counts = Counter(), Counter()
    for entry in entries:
        record = ordered[entry['sample_key']]
        counts[record['status']] += 1
        original = record['original_metadata']
        item = dict(original, sample_key=entry['sample_key'], original_metadata=original,
                    cot3_status=record['status'], origin=entry)
        preview.extend(['## ' + entry['sample_key'], '', '**Question:** ' + original['question'], '',
                        '**Choices:** ' + repr(original['choices']), '', '**Original CoT:**', '', original['unstructured_cot'], ''])
        if record['status'] == 'OK':
            parsed = parse_result(record['attempts'][-1]['generation']['text'], original['unstructured_cot'])
            expected = [dict(stage=s['stage'], **tokenizer.truncate(s['text'])) for s in parsed['steps']]
            if record['steps'] != expected or record['removed_final_sentence'] != parsed['removed_final_sentence']:
                raise ValueError('journal result differs from saved raw output/tokenization')
            item.update(cot_steps=record['steps'], removed_final_sentence=record['removed_final_sentence'])
            preview.extend(['**Removed final sentence:**', '', record['removed_final_sentence'] or '(none)', ''])
            for step in record['steps']:
                truncation[step['stage']] += int(step['truncated'])
                preview.extend([f'**{step["stage"]}: {step["tokens_before_truncation"]} → {step["tokens"]} tokens**', '',
                                'Before truncation: ' + step['original_generated_text'], '',
                                'Final: ' + step['text'], ''])
        else:
            item.update(cot_steps=None, error=record['error'])
            preview.extend(['**FAILED:** ' + record['error'], ''])
        lines.append(audit.json_line(item))
    c.write_text(folder / 'pilot_manifest.jsonl', ''.join(lines))
    c.write_text(folder / 'preview.md', '\n'.join(preview))
    report = dict(status='PILOT_PASS' if counts['OK'] == 20 else 'PILOT_FAILED',
                  rows_requested=20, rows_recorded=len(records), counts=dict(counts),
                  truncated_steps_by_stage=dict(truncation), audio_content_read=False,
                  semantic_fidelity='MANUAL_REVIEW_REQUIRED', step_limit=60,
                  removed_final_sentence_policy=REMOVED_SENTENCE_POLICY,
                  token_policy='native Samsone normalized body, no EOS/header; first sixty IDs, no rewrite retry',
                  generation_attempts=sum(len(r['attempts']) for r in records),
                  retried_rows=sum(len(r['attempts']) > 1 for r in records),
                  extra_generation_attempts=sum(len(r['attempts']) - 1 for r in records))
    c.write_json(folder / 'pilot_report.json', report)
    return report


def validate_resume(folder, records, identity, args):
    progress_path = folder / 'progress.json'
    if progress_path.exists():
        progress = c.read_json(progress_path)
        count = progress.get('rows_completed')
        if (progress.get('identity') != identity['sha256'] or type(count) is not int or
                not 0 <= count <= len(records)):
            raise ValueError('progress identity/count conflicts with durable journal')
    for record in records:
        original = audit.read_record(args.data_dir, record['source'])
        if record.get('original_metadata') != original:
            raise ValueError('journal original metadata differs from source')
        attempts = record.get('attempts')
        if not isinstance(attempts, list) or not 1 <= len(attempts) <= args.max_attempts:
            raise ValueError('invalid journal attempt count')
        previous_error = None
        for number, attempt in enumerate(attempts, 1):
            if (attempt.get('attempt') != number or attempt.get('prompt_sha256') !=
                    c.digest(prompt.messages(original, previous_error))):
                raise ValueError('journal prompt/attempt differs from run contract')
            previous_error = attempt.get('validation_error')
        if record['status'] == 'FAILED' and (not previous_error or record.get('error') != previous_error):
            raise ValueError('failed journal row lacks its validation error')


def run(args, generator_factory=None, environment_report=None, tokenizer=None):
    manifest, entries = audit.verify(args.audit_dir, args.data_dir)
    current = environment_report or environment.check(args.model_dir, args.tokenizer_dir)
    if current['status'] != 'CPU_READY':
        c.write_json(args.output_dir.with_name(args.output_dir.name + '.environment_failure.json'), current)
        raise RuntimeError('Qwen environment is incompatible; see environment_failure.json and clone_env.sh')
    inventory = environment.model_inventory(args.model_dir)
    tokenizer = tokenizer or SamsoneText(args.tokenizer_dir)
    contract = dict(format=c.PILOT_FORMAT, audit_sha256=manifest['sha256'], selection=entries,
                    removed_final_sentence_policy=REMOVED_SENTENCE_POLICY,
                    source_identity=c.source_identity(), model_inventory=inventory,
                    tokenizer_identity=tokenizer.identity,
                    dependencies={x['component']: x.get('version') for x in current['checks']},
                    decoding=dict(dtype='bfloat16', backend='transformers_sdpa', thinking=False, do_sample=False,
                                  batch_size=1, max_input_tokens=args.max_input_tokens, max_new_tokens=args.max_new_tokens,
                                  max_attempts=args.max_attempts, seed=args.seed, step_body_token_limit=60))
    if generator_factory is None:
        from .runtime import QwenGenerator
        generator_factory = lambda: QwenGenerator(args.model_dir, args.max_input_tokens, args.max_new_tokens, args.seed)
    with c.lock(args.output_dir.with_name(args.output_dir.name + '.lock')):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config_path = args.output_dir / 'run_config.json'
        identity = c.seal(contract)
        if config_path.exists():
            if c.read_json(config_path) != identity:
                raise ValueError('pilot identity changed; use a new output directory')
        elif any(args.output_dir.iterdir()):
            raise ValueError('unknown nonempty pilot output; refusing overwrite')
        else:
            c.write_json(config_path, identity)
        c.write_json(args.output_dir / 'environment_report.json', current)
        records = load_journal(args.output_dir / 'raw_generations.jsonl', entries)
        validate_resume(args.output_dir, records, identity, args)
        completed = {r['source']['sample_key'] for r in records}
        generator = None
        try:
            for entry in entries:
                if entry['sample_key'] in completed:
                    continue
                original = audit.read_record(args.data_dir, entry)
                if generator is None:
                    generator = generator_factory()
                    c.write_json(args.output_dir / 'model_audit.json', generator.audit)
                attempts, repair_error, parsed, steps = [], None, None, None
                for attempt in range(args.max_attempts):
                    messages = prompt.messages(original, repair_error)
                    generation = generator.generate(messages)
                    item = dict(attempt=attempt + 1, prompt_sha256=c.digest(messages), generation=generation)
                    attempts.append(item)
                    try:
                        if not generation['stopped_at_eos']:
                            raise ValueError('Qwen output reached its generation limit without EOS')
                        parsed = parse_result(generation['text'], original['unstructured_cot'])
                        steps = [dict(stage=s['stage'], **tokenizer.truncate(s['text'])) for s in parsed['steps']]
                    except (ValueError, KeyError) as exc:
                        repair_error = str(exc)
                        item['validation_error'] = repair_error
                        parsed, steps = None, None
                    else:
                        break
                record = dict(source=entry, original_metadata=original, attempts=attempts,
                              status='OK' if steps is not None else 'FAILED')
                if steps is None:
                    record['error'] = repair_error
                else:
                    record.update(steps=steps, removed_final_sentence=parsed['removed_final_sentence'])
                record = c.seal(record)
                c.append_json(args.output_dir / 'raw_generations.jsonl', record)
                records.append(record)
                c.write_json(args.output_dir / 'progress.json', dict(identity=identity['sha256'], rows_completed=len(records)))
                print(f'PILOT_ROW {len(records)}/20 {entry["sample_key"]} {record["status"]}', flush=True)
            # Check source metadata and model stat again; no audio or full weight hashing.
            audit.verify(args.audit_dir, args.data_dir)
            if environment.model_inventory(args.model_dir) != inventory:
                raise ValueError('model assets changed during pilot')
            report = summarize(args.output_dir, records, entries, tokenizer)
            failure_path = args.output_dir / 'failure.json'
            if failure_path.exists():
                c.write_json(args.output_dir / 'previous_failure.json', c.read_json(failure_path))
                failure_path.unlink()
            return report
        except BaseException as exc:
            c.write_json(args.output_dir / 'failure.json', dict(error=repr(exc), traceback=traceback.format_exc(),
                                                              rows_durable=len(records)))
            raise
