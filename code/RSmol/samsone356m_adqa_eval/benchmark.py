"""Complete ADQA3000 inference, strict input binding, durable resume and local Top-1."""
import json
import os
import time
import traceback
from samsone_stage1 import common, environment
from samsone_eval import storage
from . import arguments, data, registry, runtime, scoring

PARITY_KEYS = ('generated_token_ids', 'generated_text', 'prompt_token_ids', 'prefix')


def identity(args, model, audit, text, env):
    value = dict(benchmark='adqa', model=args.model, protocol=arguments.protocol(args.dtype),
        checkpoint_sha256=model['checkpoint_sha256'], source_sha256=arguments.source_identity(args.model),
        s2_restore=model.get('s2_restore'), adqa_target=model['adqa_target'],
        input_catalog_sha256=audit['catalog_sha256'], metadata_sha256=audit['metadata_sha256'],
        native_prompt_sha256=text['native_prompt_sha256'], scoring_policy=scoring.POLICY,
        tokenizer=model['tokenizer'], text_config=model.get('text_config'),
        whisper_config=model['whisper_config'], feature_extractor_config=model.get('feature_extractor_config'),
        environment_versions={c['component']:dict(version=c.get('version'), libsndfile=c.get('libsndfile_version')) for c in env.get('checks', [])},
        torch_cuda_build=env.get('torch_cuda_build'))
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def failure_path(args):
    return args.output_dir.parent/(args.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')


def execute(args):
    start, claimed, journal, phase = time.monotonic(), False, None, 'environment'
    report = dict(status='FAILED', benchmark='adqa', model=args.model, protocol=arguments.protocol(args.dtype),
        expected_rows=registry.ROWS, rows_completed=0, rows_reused=0, training='NOT_RUN',
        scoring={'status':'NOT_RUN'}, official_script=False)
    try:
        report['environment'] = environment.check()
        if report['environment']['status'] != 'ENVIRONMENT_READY':
            raise RuntimeError('existing environment failed functional checks')
        phase = 'validate_complete_dataset'
        records, audit, catalog = data.prepare(args)
        report['dataset_audit'] = audit
        if args.expected_catalog_sha256 is not None and audit['catalog_sha256'] != args.expected_catalog_sha256:
            raise ValueError('ADQA common input catalog changed since CPU submission admission')
        phase = 'load_model'
        instance, model = runtime.construct(args, device='cuda:0', dtype='float32')
        report['model_audit'] = model
        phase = 'validate_native_text'
        report['text_audit'] = runtime.audit_inputs(instance, args, catalog)
        if (args.expected_native_prompt_sha256 is not None
                and report['text_audit']['native_prompt_sha256'] != args.expected_native_prompt_sha256):
            raise ValueError('native prompt tokens changed since common CPU submission admission')
        phase = 'claim_output'
        binding = identity(args, model, audit, report['text_audit'], report['environment'])
        storage.claim_output(args.output_dir, binding)
        claimed = True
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
                raise ValueError(f'ADQA input changed after catalog validation: row{index}, id={sample["id"]}')
            traversed += 1
            if index < report['rows_reused']:
                continue
            report['active_row'] = dict(row_index=index, id=sample['id'])
            generation = runtime.generate(instance, [sample['audio']['path']], sample['prompt'],
                question=sample['question'], verify_cache=index == 0)
            if index == 0:
                plain = runtime.generate(instance, [sample['audio']['path']], sample['prompt'],
                    question=sample['question'], observers=False)
                if any(generation[k] != plain[k] for k in PARITY_KEYS):
                    raise ValueError('observed/public native generation differs')
                generation['native_repeat_parity'] = {k:True for k in PARITY_KEYS}
            journal.append(described, generation)
            report['rows_completed'] = len(journal.rows)
            if index == 0 or (index+1) % 10 == 0:
                print(json.dumps(dict(event='ADQA_PROGRESS', model=args.model, rows_completed=len(journal.rows),
                    expected_rows=registry.ROWS, id=sample['id'], text=generation['generated_text']), ensure_ascii=False), flush=True)
        phase = 'coverage'
        if traversed != registry.ROWS or len(journal.rows) != registry.ROWS:
            raise ValueError('complete3000 coverage required before scoring')
        first = journal.rows[0]['generation']
        if (not all(first.get('native_repeat_parity', {}).get(k) is True for k in PARITY_KEYS)
                or first.get('cache_reference', {}).get('status') != 'PASS'):
            raise ValueError('first-sample cache/reference and public-generation parity missing')
        if common.file_sha(args.metadata_json) != binding['metadata_sha256']:
            raise ValueError('metadata changed during inference')
        if arguments.source_identity(args.model) != binding['source_sha256']:
            raise ValueError('evaluation source changed during inference')
        report['inference_coverage'] = dict(status='PASS', rows=traversed, generated=len(journal.rows), skipped=0)
        report['eos_stops'] = sum(r['generation']['stop_reason'] == 'eos_token' for r in journal.rows)
        phase = 'local_adqa_top1_scoring'
        report['scoring'] = scoring.run(args.output_dir, catalog, journal.rows)
        report.update(status='PASS', active_row=None)
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), failed_phase=phase)
        if isinstance(exc, data.AdmissionError):
            report.update(admission_phase=exc.phase, admission_errors=exc.errors)
        if journal is not None:
            report['rows_completed'] = len(journal.rows)
    report['elapsed_seconds'] = time.monotonic()-start
    path = args.output_dir/'evaluation_report.json' if claimed else failure_path(args)
    common.write_json(path, report)
    report['report_path'] = str(path)
    return report


def run(args):
    try:
        with storage.output_lock(args.output_dir):
            return execute(args)
    except Exception as exc:
        report = dict(status='FAILED', benchmark='adqa', model=args.model, failed_phase='output_lock_or_report',
            error=repr(exc), traceback=traceback.format_exc())
        path = failure_path(args); common.write_json(path, report)
        return dict(report, report_path=str(path))


def main(argv=None):
    args = arguments.parse(argv)
    if args.check_args:
        print(json.dumps(dict(binding=common.printable(args), protocol=arguments.protocol(), scoring=scoring.POLICY)))
        return 0
    report = run(args)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
