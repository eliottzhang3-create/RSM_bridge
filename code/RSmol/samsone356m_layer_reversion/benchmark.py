"""Run one complete official MMAR condition on an already restored native model."""
import copy
import time
import traceback
from samsone_stage1 import common, dataset
from samsone_eval import data, scoring, storage
from . import config, runtime

PARITY = ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')


def run(a, condition, instance, model, bank, prepared, binding):
    args = copy.copy(a)
    args.output_dir = a.output_dir/'conditions'/condition['id']
    records, audit, catalog, key, env, reference = prepared
    expected = dict(experiment_sha256=common.sha(binding), condition=condition)
    owned = False
    report = dict(status='RUNNING', condition=condition, rows_completed=0, rows_reused=0,
                  experiment_sha256=common.sha(binding), expected_rows=config.ROWS,
                  official_evaluation={'status': 'NOT_RUN'})
    started = time.monotonic()
    try:
        with storage.output_lock(args.output_dir):
            storage.claim_output(args.output_dir, expected)
            owned = True
            journal = storage.Journal(args.output_dir, catalog)
            report['rows_completed'] = report['rows_reused'] = reused = len(journal.rows)
            with bank.condition(condition) as intervention:
                report['intervention'] = intervention
                for sample in data.iterate(a, records):
                    index = sample['row_index']
                    described = data.describe(sample)
                    if described != catalog[index]:
                        raise ValueError('input differs from frozen catalog at row '+str(index))
                    if index < reused:
                        continue
                    with dataset.paths(sample) as paths:
                        generation = runtime.generate(instance, paths, sample['prompt'], verify_cache=index == 0)
                        if index == 0:
                            repeat = runtime.generate(instance, paths, sample['prompt'], observers=False)
                            if any(generation[k] != repeat[k] for k in PARITY):
                                raise ValueError('condition observation changed native generation')
                            generation['native_repeat_parity'] = {k: True for k in PARITY}
                    journal.append(described, generation)
                    report['rows_completed'] = len(journal.rows)
                    if index == 0 or (index+1) % 25 == 0:
                        print(__import__('json').dumps(dict(event='REVERSION_PROGRESS', condition=condition['id'],
                              completed=index+1, total=config.ROWS)), flush=True)
                if len(journal.rows) != config.ROWS:
                    raise ValueError('full1000 coverage required')
                first = journal.rows[0]['generation']
                if (first.get('cache_reference', {}).get('status') != 'PASS' or
                        not all(first.get('native_repeat_parity', {}).get(k) is True for k in PARITY)):
                    raise ValueError('condition first-row cache/native controls missing')
                if common.file_sha(a.evaluation_script) != binding['scorer_sha256']:
                    raise ValueError('official scorer changed')
                report['official_evaluation'] = scoring.run(args, records, journal.rows)
                if report['official_evaluation']['status'] != 'PASS':
                    raise RuntimeError('official1000 scoring failed')
                report['empty_answers'] = sum(not r['generation']['generated_text'] for r in journal.rows)
                report['eos_stops'] = sum(r['generation']['stop_reason'] == 'eos_token' for r in journal.rows)
            report.update(status='PASS', baseline_restored=True)
            report['raw_sha256'] = common.file_sha(journal.path)
            report['elapsed_seconds'] = time.monotonic()-started
            common.write_json(args.output_dir/'evaluation_report.json', report)
    except Exception as exc:
        report.update(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
        if owned:
            common.write_json(args.output_dir/'evaluation_report.json', report)
        else:
            common.write_json(a.output_dir/'failures'/(condition['id']+f'-{time.time_ns()}.json'), report)
    return report
