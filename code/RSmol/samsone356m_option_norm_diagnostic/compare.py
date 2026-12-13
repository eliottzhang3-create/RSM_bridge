"""Check three completed matched-batch logs, print CSV or a compact summary."""
import argparse
import csv
import json
from pathlib import Path
import sys
from .protocol import EXPERIMENTS, UPDATES, INTERVAL


def read_run(path, key):
    path = Path(path)
    if (path/'formal').is_dir():
        path /= 'formal'
    report = json.loads((path/'training_report.json').read_text(encoding='utf8'))
    if (report.get('status') != 'PASS' or report.get('experiment') != key
            or report.get('optimizer_steps') != UPDATES or report.get('checkpoint_saved') is not False
            or report.get('diagnostic_records') != UPDATES//INTERVAL):
        raise ValueError('incomplete or wrong experiment: ' + str(path))
    rows = [json.loads(line) for line in (path/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
    if [r['step'] for r in rows] != list(range(INTERVAL, UPDATES+1, INTERVAL)):
        raise ValueError('missing/duplicate diagnostic intervals: ' + str(path))
    if any(r.get('experiment') != key or not r.get('option_diagnostic') for r in rows):
        raise ValueError('wrong diagnostic row identity')
    return report, rows


def flatten(value, prefix=''):
    result = {}
    for key, item in value.items():
        name = prefix + key
        if isinstance(item, dict):
            result.update(flatten(item, name + '.'))
        else:
            result[name] = item
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in EXPERIMENTS:
        p.add_argument('--' + key.replace('_', '-'), type=Path, required=True)
    p.add_argument('--csv', action='store_true', help='print all 40 matched rows per experiment as CSV')
    args = p.parse_args()
    runs = {key: read_run(getattr(args, key), key) for key in EXPERIMENTS}
    reference_report, reference = runs['full32']
    for report, rows in runs.values():
        if (report['source']['dataset_seal'] != reference_report['source']['dataset_seal']
                or report['geometry'] != reference_report['geometry']
                or report['lr_horizon_steps'] != reference_report['lr_horizon_steps']):
            raise ValueError('different training data or schedule geometry')
        for a, b in zip(reference, rows):
            if (a['current_batch_sha256'] != b['current_batch_sha256']
                    or a['option_diagnostic']['actual_samples'] != b['option_diagnostic']['actual_samples']):
                raise ValueError('current-step samples differ between experiments')
    if args.csv:
        flat = [dict(experiment=key, step=row['step'], loss=row['loss'],
            **flatten(row['option_diagnostic'])) for key, (_, rows) in runs.items() for row in rows]
        fields = list(dict.fromkeys(k for row in flat for k in row))
        writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator='\n')
        writer.writeheader(); writer.writerows(flat)
    else:
        # Averages across sampled training updates, never a held-out evaluation.
        for key, (_, rows) in runs.items():
            exits = EXPERIMENTS[key]['exits']
            summary = dict(experiment=key, sampled_updates=len(rows), by_exit={})
            for t in range(exits):
                name = f'T{t+1}'
                observed = [r['option_diagnostic']['raw_metrics_by_exit'][name] for r in rows]
                weights = [r['option_diagnostic']['actual_samples'] for r in rows]
                summary['by_exit'][name] = {metric: sum(v[metric]*n for v,n in zip(observed, weights))/sum(weights)
                                            for metric in observed[0]}
            summary['last_update'] = rows[-1]['option_diagnostic']
            print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
