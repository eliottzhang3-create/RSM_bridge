"""Durable Eureka inference followed by the unchanged official scorer."""
import json
import os
import time
import traceback
from eureka_audio import common, data, environment, runtime
from . import storage, prompt

def run_protocol(mode,limit):
    return prompt.protocol(limit) if mode=='eval' else common.protocol(limit)

def parse_args(argv=None, mode='eval'):
    p = common.parser(__doc__)
    p.add_argument('--benchmark', choices=('mmau', 'mmar') if mode == 'eval' else ('mmau', 'mmar', 'audio'), required=True)
    p.add_argument('--score-only', action='store_true')
    a = p.parse_args(argv)
    if mode != 'eval' and a.score_only:
        p.error('score-only requires full eval')
    return prompt.resolve(a) if mode=='eval' else common.resolve(a,mode)

def failure_path(args):
    return args.output_dir.parent/(args.output_dir.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')

def binding(args, mode, model, env, catalog, records):
    return dict(schema=1, benchmark=args.benchmark, mode=mode, protocol=run_protocol(mode,args.max_new_tokens),
                source_sha256=common.source_identity(), model=model,
                environment=dict(versions=env['versions'], libsndfile=env['libsndfile'],
                                 torch_cuda_build=env['torch_cuda_build']),
                input_catalog_sha256=common.sha(catalog), official_records_sha256=common.sha(records),
                metadata_sha256=common.file_sha(args.metadata_json) if args.metadata_json else None,
                scorer_sha256=common.file_sha(args.evaluation_script) if args.evaluation_script else None)

def stored(args):
    directory = args.output_dir
    bound = json.loads((directory/'run_config.json').read_text(encoding='utf-8'))
    catalog = json.loads((directory/'input_catalog.json').read_text(encoding='utf-8'))
    records = json.loads((directory/'official_records.json').read_text(encoding='utf-8'))
    if (bound['mode'] != 'eval' or bound['benchmark'] != args.benchmark
            or bound['protocol'] != prompt.protocol(args.max_new_tokens)
            or bound['source_sha256'] != common.source_identity()
            or bound['scorer_sha256'] != common.file_sha(args.evaluation_script)
            or bound['input_catalog_sha256'] != common.sha(catalog)
            or bound['official_records_sha256'] != common.sha(records)):
        raise ValueError('saved evaluation identity or official scorer differs')
    if args.metadata_json.is_file() and bound['metadata_sha256'] != common.file_sha(args.metadata_json):
        raise ValueError('current metadata differs from the frozen evaluation')
    if len(records) != 1000 or len(catalog) != 1000:
        raise ValueError('saved full evaluation must contain exactly1000 inputs')
    return bound, records, catalog

def complete_checks(journal, expected):
    if len(journal.rows) != expected or len({r['sample']['id'] for r in journal.rows}) != expected:
        raise ValueError('incomplete/duplicate generation coverage')
    first = journal.rows[0]['generation']
    if first.get('cache_reference', {}).get('status') != 'PASS' or first.get('repeat_parity') is not True:
        raise ValueError('first-row multimodal cache/repeat controls are missing')
    from eureka_audio.cache_diagnostics import POLICY
    if first['cache_reference'].get('validation_policy') != POLICY:
        raise ValueError('cache validation policy differs; old controls cannot approve a new run')
    artifact = first.get('first_logits', {})
    path = journal.path.parent/'first_step_logits.pt'
    if artifact.get('file') != path.name or artifact.get('sha256') != common.file_sha(path):
        raise ValueError('first-step logits evidence is missing or changed')

def score_saved(args):
    """CPU-only, without model, environment probe or original audio access."""
    from samsone_eval import scoring
    bound, records, catalog = stored(args)
    journal = storage.Journal(args.output_dir, catalog, args.max_new_tokens)
    complete_checks(journal, 1000)
    result = scoring.run(args, records, journal.rows)
    report = dict(status=result['status'], benchmark=args.benchmark, rows_completed=1000,
                  official_evaluation=result, cpu_rescore=True, run_identity=bound)
    common.write_json(args.output_dir/'rescore_report.json', report)
    return report

def execute(args, mode):
    from samsone_eval import data as original_data, scoring
    selected_data=prompt if mode=='eval' else data
    claimed, journal, phase = False, None, 'environment'
    report = dict(status='FAILED', benchmark=args.benchmark, mode=mode, rows_completed=0,
                  training='NOT_RUN', protocol=run_protocol(mode,args.max_new_tokens))
    start = time.monotonic()
    try:
        # Complete reruns score saved evidence on CPU, without loading weights.
        if mode == 'eval' and (args.output_dir/'run_config.json').is_file():
            bound, records, catalog = stored(args)
            existing = storage.Journal(args.output_dir, catalog, args.max_new_tokens)
            if args.score_only or len(existing.rows) == 1000:
                return score_saved(args)
        elif args.score_only:
            raise ValueError('score-only requires an owned complete evaluation')
        env = environment.check()
        report['environment'] = env
        phase = 'prepare_data'
        records, audit, catalog = selected_data.prepare(args, mode)
        expected = 1000 if mode == 'eval' else (1 if args.benchmark == 'audio' else args.samples)
        if len(catalog) != expected or len({s['id'] for s in catalog}) != expected:
            raise ValueError('unexpected selected input coverage')
        report.update(expected_rows=expected, artifact_audit=audit)
        if mode == 'eval':
            from . import comparison
            report['comparison'] = comparison.check(args, catalog)
        phase = 'load_model'
        instance, model_audit = runtime.construct(args)
        report['model_audit'] = model_audit
        phase = 'claim_output'
        identity = binding(args, mode, model_audit, env, catalog, records)
        storage.claim(args.output_dir, identity); claimed = True
        common.write_json(args.output_dir/'model_load_report.json', model_audit)
        common.write_json(args.output_dir/'input_catalog.json', catalog)
        common.write_json(args.output_dir/'official_records.json', records)
        phase = 'resume'
        journal = storage.Journal(args.output_dir, catalog, args.max_new_tokens)
        report['rows_reused'] = len(journal.rows)
        phase = 'generation'
        count = 0
        for sample in selected_data.iterate(args, mode, records):
            index = sample['row_index']; count += 1
            if index >= expected or original_data.describe(sample) != catalog[index]:
                raise ValueError(f'input changed after catalog: {index}')
            if index < len(journal.rows):
                continue
            report['active_row'] = {'row_index': index, 'id': sample['id']}
            with data.paths(sample) as paths:
                generation = runtime.generate(instance, paths[0], sample['prompt'],
                                               limit=args.max_new_tokens, controls=index == 0)
                if index == 0:
                    repeat = runtime.generate(instance, paths[0], sample['prompt'],
                                     limit=args.max_new_tokens, observers=False)
                    if any(generation[k] != repeat[k] for k in
                           ('generated_text', 'generated_token_ids', 'decoded_token_ids', 'input')):
                        raise ValueError('observed/native generation differs')
                    generation['repeat_parity'] = True
                    first_logits = generation.pop('_first_logits')
                    import torch
                    path = args.output_dir/'first_step_logits.pt'
                    temporary = path.with_suffix('.pt.tmp')
                    torch.save(first_logits, temporary); os.replace(temporary, path)
                    generation['first_logits'] = dict(file=path.name, sha256=common.file_sha(path))
            journal.append(catalog[index], generation)
            report['rows_completed'] = len(journal.rows)
            print(json.dumps(dict(event='EUREKA_PROGRESS', task=args.benchmark, completed=len(journal.rows),
                                  expected=expected, id=sample['id'], text=generation['generated_text']),
                             ensure_ascii=False), flush=True)
        phase = 'coverage'
        if count != expected:
            raise ValueError('input traversal incomplete')
        complete_checks(journal, expected)
        if identity['source_sha256'] != common.source_identity():
            raise ValueError('runtime sources changed during inference')
        report.update(rows_completed=expected, active_row=None, run_identity=identity,
                      cache_validation=journal.rows[0]['generation']['cache_reference'],
                      empty_answers=sum(not r['generation']['generated_text'] for r in journal.rows),
                      length_stops=sum(r['generation']['stop_reason'] == 'max_new_tokens' for r in journal.rows),
                      filtered_token_count=sum(r['generation']['filtered_token_count'] for r in journal.rows))
        if mode == 'eval':
            phase = 'official_scoring'
            if common.file_sha(args.evaluation_script) != identity['scorer_sha256']:
                raise ValueError('official scorer changed during generation')
            report['official_evaluation'] = scoring.run(args, records, journal.rows)
            if report['official_evaluation']['status'] != 'PASS':
                raise ValueError('official scoring failed or denominator differs from1000')
            report['status'] = 'PASS'
        else:
            report['status'] = 'INFERENCE_PASS'
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc(), failed_phase=phase)
        if claimed and hasattr(exc, 'report'):
            report['cache_reference'] = exc.report
            diagnostic = dict(status='FAILED', cache_reference=exc.report,
                              generation_before_failed_control=getattr(exc, 'generation', None),
                              completed_eval_row=False)
            common.write_json(args.output_dir/'cache_reference_failure.json', diagnostic)
            if getattr(exc, 'first_logits', None) is not None:
                import torch
                path = args.output_dir/'failed_control_first_logits.pt'
                temporary = path.with_suffix('.pt.tmp')
                torch.save(exc.first_logits, temporary); os.replace(temporary, path)
                report['failed_control_first_logits'] = dict(file=path.name, sha256=common.file_sha(path))
        if journal is not None:
            report['rows_completed'] = len(journal.rows)
    report['seconds'] = time.monotonic()-start
    path = args.output_dir/('evaluation_report.json' if mode == 'eval' else 'inference_report.json') if claimed else failure_path(args)
    common.write_json(path, report)
    return report

def run(args, mode='eval'):
    try:
        with storage.output_lock(args.output_dir):
            return execute(args, mode)
    except Exception as exc:
        report = dict(status='FAILED', failed_phase='output_lock', error=repr(exc), traceback=traceback.format_exc())
        common.write_json(failure_path(args), report)
        return report

def main(argv=None, mode='eval'):
    args = parse_args(argv, mode)
    if args.check_args:
        print(json.dumps(dict(binding=common.printable(args), protocol=run_protocol(mode,args.max_new_tokens))))
        return 0
    report = run(args, mode)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return int(report['status'] not in ('PASS', 'INFERENCE_PASS'))

if __name__ == '__main__':
    raise SystemExit(main())
