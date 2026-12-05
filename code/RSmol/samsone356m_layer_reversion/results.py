"""Read-only raw verification and paired official-MMAR statistics; no Torch import."""
import ast
import csv
import json
from pathlib import Path
import re
from samsone_stage1 import common
from samsone_eval.storage import validate_generation
from . import config

CATEGORIES = ('Signal Layer','Perception Layer','Semantic Layer','Cultural Layer')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def matcher(path, expected_sha):
    if common.file_sha(path) != expected_sha:
        raise ValueError('saved official scorer checksum differs')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'string_match']
    if len(functions) != 1:
        raise ValueError('official string_match missing or ambiguous')
    namespace = {'re': re}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['string_match']


def rows(directory, catalog, expected, bank):
    if read(directory/'run_config.json') != expected:
        raise ValueError('condition identity differs: '+str(directory))
    report = read(directory/'evaluation_report.json')
    if (report.get('status') != 'PASS' or report.get('rows_completed') != config.ROWS or
            report.get('condition') != expected['condition'] or not report.get('baseline_restored') or
            report.get('experiment_sha256') != expected['experiment_sha256'] or
            report.get('official_evaluation', {}).get('status') != 'PASS' or
            report['official_evaluation'].get('reported_rows') != config.ROWS):
        raise ValueError('condition is incomplete/failed: '+str(directory))
    intervention = dict(bank, condition=expected['condition'], selected_equal_donor=True,
                        unselected_equal_trained=True, protected_unchanged=True)
    if report.get('intervention') != intervention:
        raise ValueError('condition intervention audit differs: '+str(directory))
    path = directory/'raw_generations.jsonl'
    if common.file_sha(path) != report.get('raw_sha256'):
        raise ValueError('raw checksum differs: '+str(path))
    result = []
    with path.open('rb') as stream:
        for index, line in enumerate(stream):
            if not line.endswith(b'\n'):
                raise ValueError('incomplete raw tail; analysis never repairs inputs')
            row = json.loads(line)
            if (index >= len(catalog) or row.get('row_index') != index or row.get('sample') != catalog[index] or
                    row.get('record_sha256') != common.sha({k:v for k,v in row.items() if k != 'record_sha256'})):
                raise ValueError('raw row identity/checksum differs')
            validate_generation(row['generation'])
            result.append(row)
    if len(result) != config.ROWS:
        raise ValueError('complete1000 raw rows required')
    first = result[0]['generation']
    if (first.get('cache_reference', {}).get('status') != 'PASS' or
            not all(first.get('native_repeat_parity', {}).get(k) is True for k in
                    ('generated_token_ids','generated_text','prompt_token_ids','prefix'))):
        raise ValueError('saved first-row cache/native controls missing')
    return result, report


def decisions(raw, match):
    return [bool(match(r['sample']['answer'], r['generation']['generated_text'], r['sample']['choices'])) for r in raw]


def verify_workers(directory, binding):
    uuids = []
    for rank in range(config.WORLD):
        worker = read(directory/'ranks'/f'rank{rank:02d}'/'worker_report.json')
        expected = [dict(condition=c['id'],status='PASS') for c in binding['conditions'][rank::config.WORLD]]
        if (worker.get('status') != 'PASS' or worker.get('rank') != rank or
                worker.get('conditions') != expected or worker.get('experiment_sha256') != common.sha(binding)):
            raise ValueError('worker coverage/identity differs: '+str(rank))
        uuid = worker.get('gpu_uuid')
        if not isinstance(uuid, str) or not uuid or uuid in uuids:
            raise ValueError('four distinct GPU UUIDs required')
        uuids.append(uuid)
    return uuids


def summarize(directory):
    directory = Path(directory)
    binding = read(directory/'run_config.json')
    if binding['protocol'] != config.protocol() or binding['conditions'] != config.conditions(binding['target']):
        raise ValueError('unexpected experiment protocol or windows')
    catalog = read(directory/'input_catalog.json')
    if common.sha(catalog) != binding['input_catalog_sha256'] or len(catalog) != config.ROWS:
        raise ValueError('catalog checksum/coverage differs')
    uuids = verify_workers(directory, binding)
    match = matcher(directory/'official_scorer.py', binding['scorer_sha256'])
    expected = dict(experiment_sha256=common.sha(binding), condition=binding['conditions'][0])
    base_raw, base_report = rows(directory/'conditions/baseline', catalog, expected, binding['layer_bank'])
    base = decisions(base_raw, match)
    base_count = sum(base)
    result, details = [], []
    for condition in binding['conditions']:
        expected['condition'] = condition
        raw, report = rows(directory/'conditions'/condition['id'], catalog, expected, binding['layer_bank'])
        actual = decisions(raw, match)
        accuracy = 100*sum(actual)/config.ROWS
        if abs(accuracy-report['official_evaluation']['total_accuracy_percent']) > 1e-8:
            raise ValueError('per-row original matcher disagrees with official CLI: '+condition['id'])
        lost = sum(b and not c for b,c in zip(base,actual))
        gained = sum(c and not b for b,c in zip(base,actual))
        drop = 100*(base_count-sum(actual))/config.ROWS
        if base_count-sum(actual) != lost-gained:
            raise ValueError('paired counts do not conserve accuracy')
        groups = {}
        for category in CATEGORIES:
            indices = [i for i,c in enumerate(catalog) if c['official_record']['category'] == category]
            total = len(indices)
            correct = sum(actual[i] for i in indices)
            groups[category] = dict(total=total,correct=correct,
                                   accuracy_percent=100*correct/total if total else None)
        if sum(g['total'] for g in groups.values()) != config.ROWS:
            raise ValueError('MMAR four-category denominator differs')
        result.append(dict(**condition, total=config.ROWS, correct=sum(actual), accuracy_percent=accuracy,
                           baseline_accuracy_percent=100*base_count/config.ROWS, drop_pp=drop,
                           baseline_correct_to_wrong=lost, baseline_wrong_to_correct=gained,
                           prediction_changed=sum(x['generation']['generated_text'] != y['generation']['generated_text']
                                                  for x,y in zip(base_raw,raw)), categories=groups))
        for i,(b,c) in enumerate(zip(base,actual)):
            details.append(dict(condition=condition['id'], row_index=i, id=catalog[i]['id'],
                                category=catalog[i]['official_record']['category'],
                                baseline_correct=b, condition_correct=c,
                                baseline_prediction=base_raw[i]['generation']['generated_text'],
                                prediction=raw[i]['generation']['generated_text']))
    for item in result:
        item['rank_by_drop'] = (1+sum(other['drop_pp'] > item['drop_pp'] for other in result
                                    if other['width'] == item['width'])) if item['width'] else None
    return dict(status='PASS', experiment_sha256=common.sha(binding), target=binding['target'], gpu_uuids=uuids,
                primary_metric=config.protocol()['primary_metric'], baseline_correct=base_count,
                baseline_accuracy_percent=100*base_count/config.ROWS, rows=config.ROWS,
                conditions=result,
                interpretation='Drop measures dependence on learned block values with all other fine-tuned modules fixed; overlapping windows are not additive.'), details


def write(directory, report, details):
    destination = Path(directory)/'analysis'
    from samsone_eval.storage import output_lock, claim_output
    with output_lock(destination):
        claim_output(destination, dict(experiment_sha256=report['experiment_sha256'],analysis_version=1))
        common.write_json(destination/'summary.json', report)
        columns = ('id','width','start','end','total','correct','accuracy_percent','baseline_accuracy_percent',
                   'drop_pp','baseline_correct_to_wrong','baseline_wrong_to_correct','prediction_changed','rank_by_drop')
        with (destination/'windows.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({k:r[k] for k in columns} for r in report['conditions'])
        with (destination/'paired_details.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
            for row in details:
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        common.write_json(destination/'ranking.json', {
            str(width):sorted((r for r in report['conditions'] if r['width']==width),key=lambda r:(-r['drop_pp'],r['start']))
            for width in (4,8) if any(r['width']==width for r in report['conditions'])})
    return destination
