"""Recomputable summaries and paired, question-level percentile intervals."""
from collections import Counter
import csv
import math
from pathlib import Path

from . import config, scoring, storage

METRICS = ('nll_choice', 'nll_vocab', 'choice_entropy', 'normalized_choice_entropy',
           'vocabulary_entropy', 'letter_mass', 'gold_margin', 'top1_top2_margin',
           'gold_probability_choice', 'gold_probability_vocab')


def validate_row(row, target):
    spec = config.TARGETS[target]
    if (row.get('schema') != config.SCHEMA or row.get('target') != target
            or row.get('benchmark') not in ('mmau', 'mmar')
            or set(row['readouts']) != set(spec['readouts'])):
        raise ValueError('question belongs to another target/readout set')
    ids = row['candidate_token_ids']
    if (len(ids) != len(row['choices']) or len(set(ids)) != len(ids)
            or len(row['prompt_token_ids']) != 256
            or any(type(i) is not int or not 0 <= i < 49152 or i in (0, 17) for i in ids)):
        raise ValueError('candidate ID/choice length differs')
    for name, item in row['readouts'].items():
        expected = scoring.selected(row, item['option_logits'], item['vocabulary_logsumexp'],
                                    item['vocabulary_entropy'], item['vocabulary_argmax_id'])
        if item != {**expected, 'execution': item['execution']}:
            raise ValueError(f'readout metrics cannot be reproduced: {row["key"]} {name}')
        trace = item['execution']['physical_schedule']
        wanted = list(range(30)) if name == 'base_full' else (
            list(config.SCHEDULE) if name.endswith('t2') else list(range(20)))
        if trace != wanted:
            raise ValueError('saved branch physical schedule differs')
    audit = {key: row[key] for key in ('prompt_token_ids', 'candidate_token_ids', 'waveform_sha256')}
    audit['metadata_input_sha256'] = row['metadata_input_sha256']
    if row['comparison_input_sha256'] != storage.digest(audit):
        raise ValueError('saved comparison input fingerprint differs')


def coverage(rows, target, manifest):
    expected = [r for benchmark in ('mmau', 'mmar') for r in manifest['records'][benchmark]]
    lookup = {r['key']: r for r in expected}
    seen = set()
    for position, row in enumerate(rows):
        validate_row(row, target)
        key = row['key']
        if key not in lookup or key in seen or row['metadata_input_sha256'] != lookup[key]['metadata_input_sha256']:
            raise ValueError(f'duplicate, foreign or changed journal input: {key}')
        if position >= len(expected) or key != expected[position]['key']:
            raise ValueError('journal must preserve the original ordered question prefix')
        # Pin all original metadata, not just the claimed fingerprint string.
        if any(row.get(k) != v for k, v in lookup[key].items()):
            raise ValueError(f'journal metadata differs: {key}')
        seen.add(key)
    return seen


def cohorts(rows):
    yield 'all', rows
    for benchmark in ('mmau', 'mmar'):
        subset = [r for r in rows if r['benchmark'] == benchmark]
        yield benchmark, subset
        for group in config.GROUPS[benchmark]:
            yield benchmark+'/'+group, [r for r in subset if r['group'] == group]


def summary(rows, names):
    result = []
    for cohort, subset in cohorts(rows):
        if not subset:
            continue
        for name in names:
            items = [r['readouts'][name] for r in subset]
            correct = sum(x['correct'] for x in items)
            row = {'cohort': cohort, 'readout': name, 'rows': len(items), 'correct': correct,
                   'accuracy': correct/len(items), 'gold_mapped_rows': sum(x['gold_index'] is not None for x in items),
                   'unmapped_gold_rows': sum(x['gold_index'] is None for x in items),
                   'ties': sum(x['tie'] for x in items)}
            for metric in METRICS:
                values = [x[metric] for x in items if x[metric] is not None]
                row[metric+'_n'] = len(values)
                row[metric+'_mean'] = math.fsum(values)/len(values) if values else None
            result.append(row)
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row)) if rows else ['cohort', 'before', 'after', 'rows']
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def paired_summary(rows, pairs, bootstrap=True):
    result = []
    for cohort, subset in cohorts(rows):
        if not subset:
            continue
        for before, after in pairs:
            changes = [scoring.paired(r['readouts'][before], r['readouts'][after]) for r in subset]
            transitions = Counter(x['transition'] for x in changes)
            item = {'cohort': cohort, 'before': before, 'after': after, 'rows': len(subset),
                    **{key: transitions[key] for key in ('corrected', 'degraded', 'both_correct', 'both_wrong')},
                    'prediction_changed': sum(x['prediction_changed'] for x in changes)}
            keys = ('delta_correct', 'delta_nll_choice', 'delta_nll_vocab', 'delta_choice_entropy',
                    'delta_letter_mass', 'delta_gold_margin', 'jsd')
            for metric in keys:
                values = [x[metric] for x in changes if x[metric] is not None]
                item[metric+'_n'] = len(values)
                item[metric+'_mean'] = math.fsum(values)/len(values) if values else None
                if values and bootstrap:
                    import numpy as np
                    data = np.asarray(values, dtype=np.float64)
                    rng = np.random.default_rng(config.SEED)
                    means = []
                    reps = config.PROTOCOL['bootstrap']['replicates']
                    for start in range(0, reps, 64):
                        indices = rng.integers(0, len(data), size=(min(64, reps-start), len(data)))
                        means.extend(data[indices].mean(axis=1).tolist())
                    lo, hi = np.quantile(means, [.025, .975]).tolist()
                    item[metric+'_ci95_low'], item[metric+'_ci95_high'] = lo, hi
            result.append(item)
    return result


def write_target(directory, rows, target, bootstrap=True):
    scores = summary(rows, config.TARGETS[target]['readouts'])
    changes = paired_summary(rows, config.PAIRS[target], bootstrap=bootstrap)
    storage.write_json(directory/'summary.json', {'status': 'PASS', 'target': target,
        'score_kind': config.PROTOCOL['score'], 'summary': scores, 'paired_summary': changes,
        'bootstrap': config.PROTOCOL['bootstrap'] if bootstrap else None})
    write_csv(directory/'summary.csv', scores)
    write_csv(directory/'paired_summary.csv', changes)
    return scores
