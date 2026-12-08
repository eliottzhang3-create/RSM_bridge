"""Versioned, gold-blind choice parsing and local ADQA Top-1 from the public spec."""
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import re
from samsone_stage1 import common
from . import data, registry

VERSION = 'adqa_choice_exact_text_or_explicit_label_v2'
POLICY = dict(version=VERSION, metric='top1_accuracy', denominator=registry.ROWS,
    normalize='strip + Unicode casefold + collapse whitespace; punctuation retained',
    accepted='exact complete choice text, standalone a..e label, or matching label + exact complete choice text',
    duplicate_choices='retain all original positions; score normalized selected answer text against gold text',
    ambiguous='conflicting text/label content or multiple distinct/unknown answers are incorrect',
    gold_used_for_parsing=False, official_script=False, source=data.SOURCE['task'])


def parse(text, choices):
    """No answer/GT argument: a parser cannot select the choice using the gold."""
    values = [data.normalized(x) for x in choices]
    if not 2 <= len(values) <= 5 or not all(values):
        raise ValueError('invalid choices')
    value = data.normalized(text)
    result = dict(status='INVALID', choice_index=None, choice_indices=[], answer=None, method=None, reason=None)
    if not value:
        return dict(result, reason='empty')
    # Handle exact text before label syntax, but refuse a bare letter that
    # simultaneously means a different literal candidate and a label.
    exact = [i for i, candidate in enumerate(values) if candidate == value]
    match = re.fullmatch(r'(?:\(([a-z])\)|([a-z])[.)])\s*(.*)', value)
    bare = re.fullmatch(r'([a-z])', value)
    label = (ord((match[1] or match[2]) if match else bare[1])-ord('a')) if match or bare else None
    body = match[3].strip() if match else ''
    if exact:
        if label is not None and not body and label not in exact:
            return dict(result, reason='ambiguous_literal_text_and_label')
        # A text-only response can identify several equivalent original slots.
        # Do not invent a unique predicted index. CSV needs only candidate text.
        return dict(status='RESOLVED', choice_index=exact[0] if len(exact) == 1 else None,
                    choice_indices=exact, answer=choices[exact[0]], method='exact_text', reason=None)
    if label is None:
        return dict(result, reason='not_one_complete_choice_or_label')
    if not 0 <= label < len(choices):
        return dict(result, reason='label_out_of_range')
    if body:
        if body not in values:
            return dict(result, reason='label_body_not_one_complete_choice')
        if values[label] != body:
            return dict(result, reason='label_text_conflict')
    return dict(status='RESOLVED', choice_index=label,
                choice_indices=[i for i, candidate in enumerate(values) if candidate == values[label]], answer=choices[label],
                method='label_and_text' if body else 'label_only', reason=None)


def evaluate(catalog, rows):
    if len(catalog) != registry.ROWS or len(rows) != registry.ROWS:
        raise ValueError('Top-1 requires complete3000 records; empty/unparsed responses remain in the denominator')
    predictions, correct, reasons, methods, groups = [], 0, Counter(), Counter(), {}
    seen = set()
    from samsone_eval.storage import validate_generation
    for i, (sample, row) in enumerate(zip(catalog, rows)):
        if (sample['row_index'] != i or sample['id'] in seen or row.get('row_index') != i
                or row.get('sample') != sample or row.get('record_sha256') != common.sha({k:v for k,v in row.items() if k != 'record_sha256'})):
            raise ValueError(f'scoring raw row/catalog/checksum mismatch: {i}')
        seen.add(sample['id'])
        generation = row['generation']
        validate_generation(generation)
        parsed = parse(generation['generated_text'], sample['choices'])
        gold_text = data.normalized(sample['answer'])
        gold = [i for i, c in enumerate(sample['choices']) if data.normalized(c) == gold_text]
        if not gold:
            raise ValueError(f'gold text does not match a listed choice: row{i}')
        good = parsed['status'] == 'RESOLVED' and data.normalized(parsed['answer']) == gold_text
        correct += int(good)
        reasons[parsed['reason'] or 'resolved'] += 1
        methods[parsed['method'] or 'invalid'] += 1
        group = groups.setdefault(str(len(sample['choices'])), dict(correct=0, total=0))
        group['correct'] += int(good); group['total'] += 1
        predictions.append(dict(id=sample['id'], row_index=i, generated_text=generation['generated_text'],
            parsed=parsed, gold_choice_index=gold[0] if len(gold) == 1 else None,
            gold_choice_indices=gold, correct=good))
    for group in groups.values():
        group['accuracy_percent'] = 100*group['correct']/group['total']
    return dict(status='PASS', metric='top1_accuracy', correct=correct, total=registry.ROWS,
                accuracy=correct/registry.ROWS, accuracy_percent=100*correct/registry.ROWS,
                invalid=sum(v for k,v in reasons.items() if k != 'resolved'),
                empty=reasons['empty'], parse_reasons=dict(reasons), parse_methods=dict(methods),
                by_choice_count=groups, policy=POLICY, official_script=False), predictions


def run(directory, catalog, rows):
    report, predictions = evaluate(catalog, rows)
    common.write_json(directory/'predictions.json', predictions)
    # CSVs always include all IDs. Empty invalid answers are not replaced by an
    # arbitrary option; submission_ready explicitly records this limitation.
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=['question', 'answer'])
    writer.writeheader()
    for prediction in predictions:
        writer.writerow(dict(question=prediction['id'], answer=prediction['parsed']['answer'] or ''))
    path = directory/'predictions.csv'
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        stream.write(buffer.getvalue()); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    report.update(csv_submission_ready=report['invalid'] == 0,
                  invalid_csv_answers='empty; never guess/fill from gold', prediction_csv=str(path))
    common.write_json(directory/'scoring_report.json', report)
    return report


def main(argv=None):
    """Rescore complete saved records on CPU, without weights/audio/ML imports."""
    import argparse
    from samsone_eval import storage
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-output-dir', type=Path, required=True)
    a = p.parse_args(argv)
    source = a.source_output_dir.expanduser().absolute()
    with storage.output_lock(source):
        config = json.loads((source/'run_config.json').read_text(encoding='utf-8'))
        catalog = json.loads((source/'input_catalog.json').read_text(encoding='utf-8'))
        if (config.get('benchmark') != 'adqa' or config.get('input_catalog_sha256') != common.sha(catalog)
                or config.get('scoring_policy') != POLICY):
            raise ValueError('saved ADQA catalog/policy identity differs')
        raw = (source/'raw_generations.jsonl').read_bytes()
        if not raw.endswith(b'\n'):
            raise ValueError('incomplete raw tail; finish/resume generation before scoring')
        rows = [json.loads(line) for line in raw.splitlines()]
        directory = source/('rescore_'+VERSION)
        directory.mkdir(exist_ok=True)
        result = run(directory, catalog, rows)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
