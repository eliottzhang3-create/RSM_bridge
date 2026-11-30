"""Complete 1000-row Samsone inference and official scoring, resumable per row."""
import json
import os
import time
import traceback

from samsone_stage1 import common, dataset, environment
from samsone_eval import data, scoring, storage
from . import arguments, runtime, comparison, registry


def parse_args(argv=None):
    return arguments.parse(argv)


def identity(args, model, catalog, key, env):
    return dict(benchmark=args.benchmark, protocol=arguments.protocol(args.dtype),
                checkpoint_sha256=model['checkpoint_sha256'],
                source_sha256=arguments.source_identity(args.model),
                model=args.model,training_run=registry.MODELS[args.model]['run'],step=registry.STEP,
                execution=model['execution'],initial_checkpoint_sha256=model['initial_checkpoint_sha256'],
                metadata_sha256=common.file_sha(args.metadata_json),
                scorer_sha256=common.file_sha(args.evaluation_script), prediction_key=key,
                input_catalog_sha256=common.sha(catalog),
                tokenizer=model['tokenizer'], text_config=model.get('text_config'),
                whisper_config=model['whisper_config'], feature_extractor_config=model.get('feature_extractor_config'),
                environment_versions={c['component']: dict(version=c.get('version'), libsndfile=c.get('libsndfile_version'))
                                      for c in env.get('checks', [])}, torch_cuda_build=env.get('torch_cuda_build'))


def failure_path(args):
    return args.output_dir.parent/(args.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')


def execute(args):
    start, claimed, journal, phase = time.monotonic(), False, None, 'environment'
    report = dict(status='FAILED', benchmark=args.benchmark, protocol=arguments.protocol(args.dtype),
                  expected_rows=arguments.ROWS, rows_completed=0, rows_reused=0, training='NOT_RUN',
                  official_evaluation={'status': 'NOT_RUN'})
    try:
        report['environment'] = environment.check()
        if report['environment']['status'] != 'ENVIRONMENT_READY':
            raise RuntimeError('existing environment failed functional checks')
        phase = 'validate_complete_dataset'
        records, audit, catalog = data.prepare(args)
        key = scoring.prediction_key(args.evaluation_script)
        report['official_artifact_audit'] = audit
        phase = 'compare_original_evaluation'
        report['comparison'] = comparison.check(args, catalog, key)
        phase = 'load_model'
        instance, model = runtime.construct(args, device='cuda:0', dtype=args.dtype)
        report['model_audit'] = model
        report.update(model=args.model,training_run=registry.MODELS[args.model]['run'],checkpoint=str(args.checkpoint),step=registry.STEP)
        if model['initial_checkpoint_sha256'] != common.file_sha(args.initial_checkpoint):
            raise ValueError('original initialization changed during model load')
        phase = 'claim_output'
        binding = identity(args, model, catalog, key, report['environment'])
        storage.claim_output(args.output_dir, binding)
        claimed = True
        report['run_identity'] = binding
        common.write_json(args.output_dir/'input_catalog.json', catalog)
        phase = 'resume_journal'
        journal = storage.Journal(args.output_dir, catalog)
        report['rows_reused'] = report['rows_completed'] = len(journal.rows)
        phase = 'inference'
        traversed = 0
        for sample in data.iterate(args, records):
            index = sample['row_index']
            described = data.describe(sample)
            if described != catalog[index]:
                raise ValueError(f'input changed after catalog validation: row={index}, id={sample["id"]}')
            traversed += 1
            if index < report['rows_reused']:
                continue
            report['active_row'] = dict(row_index=index, id=sample['id'])
            with dataset.paths(sample) as paths:
                generation = runtime.generate(instance, paths, sample['prompt'], verify_cache=index == 0 and args.model != 'full')
                if index == 0:
                    reference = runtime.generate(instance, paths, sample['prompt'], observers=False)
                    keys = ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')
                    if any(generation[k] != reference[k] for k in keys):
                        raise ValueError('observed inference differs from configured public inference')
                    generation['native_repeat_parity'] = {k: True for k in keys}
            journal.append(described, generation)
            report['rows_completed'] = len(journal.rows)
            if (index+1) % 10 == 0 or index == 0:
                print(json.dumps(dict(event='EVALUATION_PROGRESS', benchmark=args.benchmark,
                                      rows_completed=len(journal.rows), expected_rows=arguments.ROWS,
                                      last_id=sample['id'], last_text=generation['generated_text']), ensure_ascii=False), flush=True)
        phase = 'coverage'
        if traversed != arguments.ROWS or len(journal.rows) != arguments.ROWS:
            raise ValueError('full benchmark coverage is incomplete; official scoring blocked')
        parity = journal.rows[0]['generation'].get('native_repeat_parity', {})
        if not all(parity.get(k) is True for k in ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')):
            raise ValueError('first-sample public inference parity is missing')
        if args.model != 'full' and journal.rows[0]['generation'].get('cache_reference', {}).get('status') != 'PASS':
            raise ValueError('first-sample recurrent cache/reference parity is missing')
        report['inference_coverage'] = dict(status='PASS', rows=traversed, generated=len(journal.rows), skipped=0)
        report['empty_answers'] = sum(not r['generation']['generated_text'] for r in journal.rows)
        report['eos_stops'] = sum(r['generation']['stop_reason'] == 'eos_token' for r in journal.rows)
        phase = 'official_scoring'
        if scoring.prediction_key(args.evaluation_script) != key or common.file_sha(args.evaluation_script) != binding['scorer_sha256']:
            raise ValueError('official scorer changed during inference')
        report['official_evaluation'] = scoring.run(args, records, journal.rows)
        if report['official_evaluation']['status'] != 'PASS':
            raise RuntimeError(report['official_evaluation']['error'])
        report.update(status='PASS', active_row=None)
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), failed_phase=phase)
        if journal is not None:
            report['rows_completed'] = len(journal.rows)
        if claimed and phase != 'official_scoring':
            (args.output_dir/'official_evaluation.txt').write_text(
                f'BLOCKED: incomplete or invalid inference. phase={phase}\nerror={exc!r}\n', encoding='utf-8')
    report['elapsed_seconds'] = time.monotonic()-start
    path = (args.report or args.output_dir/'evaluation_report.json') if claimed else failure_path(args)
    common.write_json(path, report)
    report['report_path'] = str(path)
    return report


def run(args):
    try:
        with storage.output_lock(args.output_dir):
            return execute(args)
    except Exception as exc:
        report = dict(status='FAILED', benchmark=args.benchmark, failed_phase='output_lock_or_report',
                      error=repr(exc), traceback=traceback.format_exc())
        path = failure_path(args)
        common.write_json(path, report)
        report['report_path'] = str(path)
        return report


def main(argv=None):
    args = parse_args(argv)
    if args.check_args:
        print(json.dumps(dict(binding=common.printable(args), protocol=arguments.protocol(args.dtype))))
        return 0
    report = run(args)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
