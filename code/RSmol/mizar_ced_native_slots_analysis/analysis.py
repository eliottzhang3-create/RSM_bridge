"""CPU reanalysis: equal-question summaries, paired outcomes and RQ tables."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import tarfile
import numpy as np
from mizar_ced_loop_exit_analysis import config as parent_config, reports, scoring, storage
from . import artifacts, config


def save_csv(path, rows):
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None:
        Path(path).write_text('', encoding='utf-8')
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(iterator)


def mean_ci(values, bootstrap=True):
    data = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if not len(data):
        return {'n': 0, 'mean': None, 'ci95_low': None, 'ci95_high': None}
    result = {'n': len(data), 'mean': float(data.mean()), 'ci95_low': None, 'ci95_high': None}
    if bootstrap:
        rng = np.random.default_rng(config.SEED)
        reps, means = config.PROTOCOL['bootstrap']['replicates'], []
        for start in range(0, reps, 64):
            indices = rng.integers(0, len(data), size=(min(64, reps-start), len(data)))
            means.extend(data[indices].mean(axis=1).tolist())
        result['ci95_low'], result['ci95_high'] = map(float, np.quantile(means, [.025, .975]))
    return result


def behavior_proxies(rows):
    return [{**r, 'readouts': {condition+'/'+name: value for condition in config.CONDITIONS
        for name, value in r['conditions'][condition]['readouts'].items()}} for r in rows]


def gains(rows, target, bootstrap):
    full = 'mesh_t2' if target == 'mesh' else 'recursive_t2'
    early = ('mesh_t1_direct', 'mesh_t1_bridge') if target == 'mesh' else ('recursive_t1',)
    result = []
    for cohort, subset in reports.cohorts(rows):
        if not subset:
            continue
        for start in early:
            values = {name: [] for name in ('clean_gain', 'silence_gain', 'clean_minus_silence_gain')}
            for row in subset:
                left = row['conditions']['clean']['readouts']
                right = row['conditions']['silence']['readouts']
                clean = int(left[full]['correct'])-int(left[start]['correct'])
                silence = int(right[full]['correct'])-int(right[start]['correct'])
                values['clean_gain'].append(clean)
                values['silence_gain'].append(silence)
                values['clean_minus_silence_gain'].append(clean-silence)
            result.append({'cohort': cohort, 'early': start, 'full': full,
                           **{key: mean_ci(value, bootstrap) for key, value in values.items()}})
    return result


def routing_rows(rows):
    for row in rows:
        for condition in config.CONDITIONS:
            routing = row['conditions'][condition]['observation'].get('routing', {})
            for phase_direction, item in routing.items():
                phase, direction = phase_direction.split('/')
                for region in config.REGIONS:
                    probabilities = item['probabilities'][region]['mean']
                    if not isinstance(probabilities, list) or all(x is None for x in probabilities):
                        continue
                    yield {'key': row['key'], 'benchmark': row['benchmark'], 'group': row['group'],
                        'condition': condition, 'phase': phase, 'direction': direction, 'region': region,
                        'tokens': item['entropy'][region]['finite_tokens'],
                        **{f'p{b}': probabilities[b] for b in range(5)},
                        **{f'assignment{b}': item['argmax_assignment'][region]['mean'][b] for b in range(5)},
                        'entropy': item['entropy'][region]['mean'],
                        'max_probability': item['max_probability'][region]['mean']}


def flatten_observations(rows):
    for row in rows:
        for condition in config.CONDITIONS:
            observations = row['conditions'][condition]['observation']
            for category in ('sources', 'layers', 'memory', 'read', 'loop_routing'):
                def walk(value, path=()):
                    if isinstance(value, dict) and set(value) == {'mean', 'finite_tokens'}:
                        def scalar_means(means, counts, indices=()):
                            if isinstance(means, list):
                                for i, mean in enumerate(means):
                                    yield from scalar_means(mean, counts[i], indices+(i,))
                            else:
                                yield indices, means, counts
                        for indices, mean, count in scalar_means(value['mean'], value['finite_tokens']):
                            yield {'key': row['key'], 'benchmark': row['benchmark'], 'group': row['group'],
                                'condition': condition, 'category': category, 'metric_path': '/'.join(path),
                                'component': '/'.join(map(str, indices)), 'token_mean': mean, 'finite_tokens': count}
                    elif isinstance(value, dict):
                        for key, item in value.items():
                            yield from walk(item, path+(key,))
                yield from walk(observations.get(category, {}))


def lens_rows(rows):
    for row in rows:
        for condition in config.CONDITIONS:
            for phase, items in row['conditions'][condition]['lenses'].items():
                for slot, value in items.items():
                    yield {'key': row['key'], 'benchmark': row['benchmark'], 'group': row['group'],
                        'condition': condition, 'phase': phase, 'slot_or_read': slot,
                        'correct': value['correct'], 'prediction_letter': value['prediction_letter'],
                        'gold_index': value['gold_index'], 'nll_choice': value['nll_choice'],
                        'nll_vocab': value['nll_vocab'], 'letter_mass': value['letter_mass'],
                        'normalized_choice_entropy': value['normalized_choice_entropy'],
                        'gold_margin': value['gold_margin'], 'input_rms': value['input_rms'],
                        'zero_vector': value['zero_vector'], 'gold_vocab_rank': value['gold_vocab_rank_competition']}


def geometry_summary(rows):
    # The full per-question vectors already live in questions.jsonl. Avoid a
    # multi-million-line duplicate long CSV on the shared filesystem.
    totals = {}
    for row in flatten_observations(rows):
        if row['token_mean'] is None:
            continue
        for cohort in ('all', row['benchmark'], row['benchmark']+'/'+row['group']):
            key = (cohort, row['condition'], row['category'], row['metric_path'], row['component'])
            count, total = totals.get(key, (0, 0.))
            totals[key] = (count+1, total+row['token_mean'])
    for (cohort, condition, category, path, component), (count, total) in sorted(totals.items()):
        yield {'cohort': cohort, 'condition': condition, 'category': category,
            'metric_path': path, 'component': component, 'questions_n': count,
            'equal_question_mean': total/count}


def routing_contrasts(rows, bootstrap):
    """Only prespecified clean region contrasts on all/MMAU/MMAR; per-question CIs."""
    result = []
    pairs = (('audio', 'options'), ('audio', 'decision'), ('options', 'decision'))
    for cohort in ('all', 'mmau', 'mmar'):
        selected = rows if cohort == 'all' else [r for r in rows if r['benchmark'] == cohort]
        for phase in config.PHASES:
            for direction in ('write', 'read'):
                route_key = phase+'/'+direction
                for left, right in pairs:
                    valid = []
                    for row in selected:
                        routes = row['conditions']['clean']['observation'].get('routing', {})
                        if route_key not in routes:
                            continue
                        item = routes[route_key]['probabilities']
                        a, b = item[left]['mean'], item[right]['mean']
                        if a is not None and b is not None and all(x is not None for x in a+b):
                            valid.append((a, b))
                    for slot in range(5):
                        values = [b[slot]-a[slot] for a, b in valid]
                        result.append({'cohort': cohort, 'condition': 'clean', 'phase': phase,
                            'direction': direction, 'before_region': left, 'after_region': right,
                            'slot': slot, **mean_ci(values, bootstrap)})
    return result


def target(directory, rows, name, bootstrap=True):
    names = [condition+'/'+readout for condition in config.CONDITIONS for readout in parent_config.TARGETS[name]['readouts']]
    proxies = behavior_proxies(rows)
    pairs = [(condition+'/'+a, condition+'/'+b) for condition in config.CONDITIONS
             for a, b in parent_config.PAIRS[name]]
    pairs.extend(('silence/'+r, 'clean/'+r) for r in parent_config.TARGETS[name]['readouts'])
    scores = reports.summary(proxies, names)
    paired = reports.paired_summary(proxies, pairs, bootstrap=bootstrap)
    benefit = gains(rows, name, bootstrap)
    directory = Path(directory)
    report = {'status': 'PASS', 'target': name, 'questions': len(rows),
        'summary': scores, 'paired_summary': paired, 'gain_interactions': benefit,
        'units': 'accuracy_fraction_not_percentage; natural_log_NLL_and_entropy',
        'region_statistics': 'per_question_token_mean_no_token_pseudoreplication',
        'lens': 'frozen_probe_readability_not_native_slot_necessity_or_sufficiency',
        'bootstrap': config.PROTOCOL['bootstrap'] if bootstrap else None}
    storage.write_json(directory/'summary.json', report)
    reports.write_csv(directory/'behavior_summary.csv', scores)
    reports.write_csv(directory/'paired_summary.csv', paired)
    save_csv(directory/'routing_question_means.csv', routing_rows(rows))
    save_csv(directory/'geometry_summary.csv', geometry_summary(rows))
    save_csv(directory/'decision_lenses.csv', lens_rows(rows))
    if name == 'mesh':
        save_csv(directory/'routing_region_contrasts.csv', routing_contrasts(rows, bootstrap))
    return report


def _collect_unlocked(root, bootstrap=True, archive=True):
    from . import worker
    root = Path(root)
    all_rows, configs = {}, {}
    for name in config.TARGETS:
        directory = root/name
        identity = storage.read_json(directory/'run_config.json')
        manifest = storage.read_json(directory/'input_manifest.json')
        report = storage.read_json(directory/'analysis_report.json')
        rows = storage.journal(directory/'questions.jsonl')
        if (identity['schema'] != config.SCHEMA or identity['target'] != name
                or identity['protocol'] != config.PROTOCOL or report.get('status') != 'PASS'
                or identity['dataset_sha256'] != manifest['dataset_sha256']
                or storage.digest(manifest['records']) != manifest['dataset_sha256']
                or len(worker.coverage(rows, name, manifest, directory)) != 2000):
            raise ValueError(f'{name}: no complete PASS/native identity')
        selected = set(worker.trace_selection(manifest))
        if set(identity['trace_keys']) != selected or sum(r['full_source_trace'] for r in rows) != len(selected):
            raise ValueError('raw source trace selection differs from fixed100 question contract')
        for row in rows:
            if row['full_source_trace'] != (row['key'] in selected):
                raise ValueError('source trace membership differs from manifest')
            expected_shapes = {'region_masks': [len(config.REGIONS), 383],
                'clean/decision_sources': [4, 576], 'silence/decision_sources': [4, 576]}
            if name == 'mesh':
                expected_shapes.update({c+'/route_probabilities': [3, 2, 383, 5] for c in config.CONDITIONS})
            if row['full_source_trace']:
                expected_shapes.update({c+'/full_sources': [4, 383, 576] for c in config.CONDITIONS})
            for array_name, shape in expected_shapes.items():
                if row['array_artifact']['arrays'].get(array_name, {}).get('shape') != shape:
                    raise ValueError('production artifact missing mandatory native array: '+array_name)
            artifacts.verify(directory, row, inspect=True)
        for condition in config.CONDITIONS:
            anchors = {f'{r["benchmark"]}:{r["row_index"]}' for r in rows
                if r['conditions'][condition]['native_equivalence']
                and r['conditions'][condition]['native_equivalence'].get('status') == 'PASS'
                and r['conditions'][condition]['native_equivalence'].get('compared_vocabulary_logits') == 49152
                and r['conditions'][condition]['native_equivalence'].get('observer_vs_unobserved_max_abs') == 0}
            if not {f'{b}:{i}' for b in ('mmau', 'mmar') for i in (0, 1, 2, 999)} <= anchors:
                raise ValueError('missing observer/native first3/last alignment anchors')
        target(directory, rows, name, bootstrap)
        all_rows[name], configs[name] = {r['key']: r for r in rows}, identity
    if (configs['mesh']['dataset_sha256'] != configs['recursive']['dataset_sha256']
            or configs['mesh']['sources'] != configs['recursive']['sources']
            or configs['mesh']['trace_keys'] != configs['recursive']['trace_keys']):
        raise ValueError('models used different dataset/source/trace contracts')
    for key, mesh in all_rows['mesh'].items():
        recursive = all_rows['recursive'][key]
        for condition in config.CONDITIONS:
            if mesh['conditions'][condition]['input_audit']['comparison_input_sha256'] != recursive['conditions'][condition]['input_audit']['comparison_input_sha256']:
                raise ValueError('cross-model text/candidate/waveform inputs differ')
    combined = root/'combined'
    combined.mkdir(exist_ok=True)
    interactions = []
    for cohort, mesh_rows in reports.cohorts(list(all_rows['mesh'].values())):
        if not mesh_rows:
            continue
        for early in ('mesh_t1_direct', 'mesh_t1_bridge'):
            for condition in config.CONDITIONS:
                values = []
                for row in mesh_rows:
                    mesh = row['conditions'][condition]['readouts']
                    recursive = all_rows['recursive'][row['key']]['conditions'][condition]['readouts']
                    values.append((int(mesh['mesh_t2']['correct'])-int(mesh[early]['correct']))-
                        (int(recursive['recursive_t2']['correct'])-int(recursive['recursive_t1']['correct'])))
                interactions.append({'cohort': cohort, 'condition': condition, 'mesh_early': early,
                                      'contrast': 'mesh_gain_minus_recursive_gain', **mean_ci(values, bootstrap)})
    storage.write_json(combined/'summary.json', {'status': 'PASS', 'questions': 2000,
        'native_trajectories': 8000, 'behavior_decisions': 20000, 'gain_interactions': interactions,
        'dataset_sha256': configs['mesh']['dataset_sha256'], 'protocol': config.PROTOCOL})
    reports.write_csv(combined/'gain_interactions.csv', interactions)
    if archive:
        destination = root/'mizar_ced_native_slots_results.tar.gz'
        temporary = destination.with_suffix('.gz.tmp')
        with tarfile.open(temporary, 'w:gz') as tar:
            for name in config.TARGETS:
                for path in sorted((root/name).rglob('*')):
                    if path.is_file() and (path.suffix in ('.json', '.jsonl', '.csv', '.npz')):
                        tar.add(path, arcname=path.relative_to(root).as_posix())
            for path in combined.iterdir():
                if path.is_file() and path.suffix in ('.json', '.csv', '.jsonl'):
                    tar.add(path, arcname=path.relative_to(root).as_posix())
        temporary.replace(destination)
    print(json.dumps({'event': 'NATIVE_SLOTS_COLLECTED', 'status': 'PASS', 'questions': 2000,
        'output': str(root), 'archive': str(root/'mizar_ced_native_slots_results.tar.gz') if archive else None}), flush=True)


def collect(root, bootstrap=True, archive=True):
    with storage.lock(Path(root)/'combined'):
        return _collect_unlocked(root, bootstrap, archive)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=config.OUTPUT)
    parser.add_argument('--no-archive', action='store_true')
    args = parser.parse_args(argv)
    collect(args.output_root, archive=not args.no_archive)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
