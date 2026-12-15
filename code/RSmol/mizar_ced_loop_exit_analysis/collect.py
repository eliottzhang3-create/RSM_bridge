"""CPU-only merge/export. Works on returned folders without weights or audio."""
import argparse
import json
from pathlib import Path
import tarfile

from . import config, reports, scoring, storage


def collect(root, bootstrap=True, archive=True):
    all_rows, inputs, identities = {}, {}, {}
    for target in config.TARGETS:
        directory = root/target
        identity = storage.read_json(directory/'run_config.json')
        report = storage.read_json(directory/'analysis_report.json')
        manifest = storage.read_json(directory/'input_manifest.json')
        rows = storage.journal(directory/'questions.jsonl')
        if (identity.get('schema') != config.SCHEMA or identity.get('target') != target
                or identity.get('protocol') != config.PROTOCOL or report.get('status') != 'PASS'
                or identity['dataset_sha256'] != manifest['dataset_sha256']
                or storage.digest(manifest['records']) != manifest['dataset_sha256']
                or len(reports.coverage(rows, target, manifest)) != 2000):
            raise ValueError(f'{target}: missing PASS or invalid complete2000 identity/coverage')
        if target != 'base':
            required = {f'{benchmark}:{i}' for benchmark in ('mmau', 'mmar') for i in (0, 1, 2, 999)}
            checked = set()
            for row in rows:
                check = row['native_equivalence']
                if check:
                    if check.get('status') != 'PASS' or check.get('compared_vocabulary_logits') != 49152:
                        raise ValueError('invalid native equivalence evidence')
                    checked.add(f'{row["benchmark"]}:{row["row_index"]}')
            if not required <= checked:
                raise ValueError('missing first3/last native equivalence evidence')
        identities[target] = identity
        all_rows[target] = {r['key']: r for r in rows}
        inputs[target] = manifest['dataset_sha256']
    if len(set(inputs.values())) != 1:
        raise ValueError('three model input datasets differ')
    # The same analysis and legacy source files must have been used; per-route
    # training files are independently pinned by their strict loaders.
    def common_sources(value):
        return {k: v for k, v in value['sources'].items()
                if not k.startswith('mellow_official_training_c8204d8_adamw_cosine/')
                and not k.startswith('/')}
    if any(common_sources(v) != common_sources(identities['base']) for v in identities.values()):
        raise ValueError('analysis/shared source versions differ across targets')
    keys = list(all_rows['base'])
    merged = []
    for key in keys:
        base = all_rows['base'][key]
        row = {k: v for k, v in base.items() if k not in ('target', 'readouts', 'record_sha256', 'native_equivalence', 'prefix_sha256')}
        row['readouts'] = {}
        row['prefix_sha256_by_target'] = {}
        for target in config.TARGETS:
            source = all_rows[target][key]
            if source['comparison_input_sha256'] != base['comparison_input_sha256']:
                raise ValueError(f'tokenization or fixed20 waveform differs across models: {key}')
            row['readouts'].update(source['readouts'])
            row['prefix_sha256_by_target'][target] = source['prefix_sha256']
        merged.append(row)
    names = [name for spec in config.TARGETS.values() for name in spec['readouts']]
    pairs = [pair for value in config.PAIRS.values() for pair in value]
    pairs += [('base_full', 'recursive_t2'), ('base_full', 'mesh_t2'), ('recursive_t2', 'mesh_t2')]
    directory = root/'combined'
    with storage.lock(directory):
        scores = reports.summary(merged, names)
        changes = reports.paired_summary(merged, pairs, bootstrap=bootstrap)
        storage.write_json(directory/'summary.json', {'status': 'PASS', 'questions': 2000,
            'readouts': names, 'readout_decisions': 12000, 'summary': scores,
            'paired_summary': changes, 'protocol': config.PROTOCOL,
            'dataset_sha256': inputs['base'], 'checkpoint_sha256': {
                name: value['checkpoint']['sha256'] for name, value in identities.items()},
            'bootstrap_executed': bootstrap})
        reports.write_csv(directory/'summary.csv', scores)
        reports.write_csv(directory/'paired_summary.csv', changes)
        # Rebuild exports atomically; the durable original journals are read-only.
        for filename, values in (
            ('questions_merged.jsonl', merged),
            ('paired_changes.jsonl', ({'key': r['key'], 'benchmark': r['benchmark'], 'group': r['group'],
                'before': before, 'after': after, **scoring.paired(r['readouts'][before], r['readouts'][after])}
                for r in merged for before, after in pairs))):
            tmp = directory/(filename+'.tmp')
            with tmp.open('w', encoding='utf-8', newline='\n') as stream:
                for value in values:
                    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False)+'\n')
            tmp.replace(directory/filename)
    if archive:
        archive_path = root/'mizar_ced_loop_exit_results.tar.gz'
        tmp = root/'mizar_ced_loop_exit_results.tar.gz.tmp'
        with tarfile.open(tmp, 'w:gz') as tar:
            for target in config.TARGETS:
                for name in ('run_config.json', 'input_manifest.json', 'questions.jsonl',
                             'analysis_report.json', 'summary.json', 'summary.csv', 'paired_summary.csv'):
                    path = root/target/name
                    tar.add(path, arcname=target+'/'+name)
            for path in directory.iterdir():
                if path.is_file() and path.suffix in ('.json', '.jsonl', '.csv'):
                    tar.add(path, arcname='combined/'+path.name)
        tmp.replace(archive_path)
    print(json.dumps({'status': 'PASS', 'questions': 2000, 'readout_decisions': 12000,
        'output': str(directory), 'archive': str(root/'mizar_ced_loop_exit_results.tar.gz') if archive else None}), flush=True)
    return merged


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=config.OUTPUT)
    args = parser.parse_args(argv)
    collect(args.output_root)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
