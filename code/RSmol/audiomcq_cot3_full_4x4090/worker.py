"""Single visible GPU worker with immutable nominal batches and auditable retries."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
import traceback

from audiomcq_cot3 import common as b, environment
from audiomcq_cot3.pilot import parse_result
from audiomcq_cot3.samsone_text import SamsoneText
from . import common as c
from .runtime import BatchQwen, generate_safe


def validate_generation(generation, original, tokenizer):
    if not generation['stopped_at_eos']:
        raise ValueError('Qwen output reached its generation limit without EOS')
    parsed = parse_result(generation['text'], original['unstructured_cot'])
    steps = [dict(stage=s['stage'], **tokenizer.truncate(s['text'])) for s in parsed['steps']]
    return parsed, steps


def make_records(tasks, reader, generator, tokenizer, attempts_limit):
    originals = [reader.read(t) for t in tasks]
    records = [dict(task=t, original_metadata=row, attempts=[]) for t, row in zip(tasks, originals)]
    pending = list(range(len(tasks)))
    errors = {}
    for attempt in range(attempts_limit):
        messages = [c.messages(originals[i], errors.get(i)) for i in pending]
        generations = generate_safe(generator, messages)
        again = []
        for index, msg, generation in zip(pending, messages, generations):
            if attempt == 0 and (b.digest(msg) != tasks[index]['prompt_sha256'] or
                                 generation['input_tokens'] != tasks[index]['input_tokens']):
                raise ValueError('batch input tokens/prompt differ from CPU preparation')
            record = records[index]
            item = dict(attempt=attempt + 1, prompt_sha256=b.digest(msg), generation=generation)
            record['attempts'].append(item)
            try:
                parsed, steps = validate_generation(generation, originals[index], tokenizer)
            except (ValueError, KeyError) as exc:
                errors[index] = str(exc)
                item['validation_error'] = str(exc)
                record.update(status='FAILED', error=str(exc))
                again.append(index)
            else:
                record.pop('error', None)
                record.update(status='OK', steps=steps, removed_final_sentence=parsed['removed_final_sentence'])
        pending = again
        if not pending:
            break
    return records


def validate_record(record, task, reader, tokenizer, config):
    if record.get('task') != task or record.get('original_metadata') != reader.read(task):
        raise ValueError('batch original metadata/task differs from source')
    attempts = record.get('attempts')
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= config['decoding']['max_attempts']:
        raise ValueError('invalid durable generation attempt count')
    previous = None
    parsed, steps = None, None
    for index, item in enumerate(attempts, 1):
        if index > 1 and previous is None:
            raise ValueError('unnecessary content retry in durable record')
        msg = c.messages(record['original_metadata'], previous)
        if item.get('attempt') != index or item.get('prompt_sha256') != b.digest(msg):
            raise ValueError('durable prompt/attempt mismatch')
        generation = item['generation']
        if index == 1 and generation['input_tokens'] != task['input_tokens']:
            raise ValueError('durable input token count mismatch')
        try:
            parsed, steps = validate_generation(generation, record['original_metadata'], tokenizer)
        except (ValueError, KeyError) as exc:
            previous, parsed, steps = str(exc), None, None
            if item.get('validation_error') != previous:
                raise ValueError('durable validation error differs from raw generation')
        else:
            previous = None
            if 'validation_error' in item:
                raise ValueError('durable success has an unexpected validation error')
    if steps is not None:
        if (record.get('status') != 'OK' or record.get('steps') != steps or
                record.get('removed_final_sentence') != parsed['removed_final_sentence']):
            raise ValueError('durable steps/status differ from raw generation')
    elif record.get('status') != 'FAILED' or record.get('error') != previous or len(attempts) != config['decoding']['max_attempts']:
        raise ValueError('invalid durable FAILED record')


def load_batches(run, rank, groups, config, reader, tokenizer):
    directory = c.rank_dir(run, rank) / 'batches'
    available = {p.name: p for p in c.batch_paths(directory)}
    records, completed = {}, set()
    for number, tasks in enumerate(groups):
        name = f'batch_{number:08d}.json'
        if name not in available:
            continue
        item = b.read_json(available.pop(name))
        b.unseal(item)
        if (item.get('run_sha256') != config['sha256'] or item.get('rank') != rank or
                item.get('batch_id') != number or len(item.get('records', [])) != len(tasks)):
            raise ValueError('immutable batch identity/size changed')
        for task, record in zip(tasks, item['records']):
            validate_record(record, task, reader, tokenizer, config)
            index = task['eligible_index']
            if index in records:
                raise ValueError('duplicate immutable sample')
            records[index] = record
        completed.add(number)
    if available:
        raise ValueError('unknown batch ID beyond the frozen task plan')
    progress = c.rank_dir(run, rank) / 'progress.json'
    if progress.exists():
        data = b.read_json(progress)
        count = data.get('rows_completed')
        if data.get('run_sha256') != config['sha256'] or type(count) is not int or not 0 <= count <= len(records):
            raise ValueError('progress identity/count conflicts with immutable batches')
    return records, completed


def run(run_dir, rank, generator_factory=None, tokenizer=None, wait_for_continue=False, check_environment=True):
    started = time.monotonic()
    config, prepared = c.load_run(run_dir, check_assets=True)
    if not 0 <= rank < c.WORLD:
        raise ValueError('rank must be 0..3')
    if check_environment:
        report = environment.check(Path(config['model_dir']), Path(config['tokenizer_dir']))
        if report['status'] != 'CPU_READY' or report['checks'] != config['environment']['checks']:
            raise ValueError('worker environment differs from CPU preparation')
    tokenizer = tokenizer or SamsoneText(config['tokenizer_dir'])
    tasks = list(c.lines(c.rank_dir(run_dir, rank) / 'tasks.jsonl'))
    if len(tasks) != prepared['tasks'][rank]['count'] or any(t['rank'] != rank or t['eligible_index'] % c.WORLD != rank for t in tasks):
        raise ValueError('worker task rank/coverage mismatch')
    groups = list(c.batches(tasks, config['decoding']['batch_size']))
    folder = c.rank_dir(run_dir, rank)
    generator = None
    with c.termination_guard(), b.lock(folder / 'worker.lock'), c.SourceReader(config['data_dir']) as reader:
        try:
            records, completed = load_batches(run_dir, rank, groups, config, reader, tokenizer)
            counts = Counter(r['status'] for r in records.values())
            warmup = min(16, len(tasks))
            released = False

            def release_if_ready():
                nonlocal released
                if released or len(records) < warmup:
                    return
                # A small rank-0 single/batch comparison is recorded, not used as a
                # bitwise gate: BF16 greedy outputs can differ across batch sizes.
                probe_path = folder / 'batch1_comparison.json'
                if rank == 0 and generator is not None and not probe_path.exists():
                    probes = []
                    for group in groups:
                        for task in group:
                            if len(probes) == warmup:
                                break
                            record = records.get(task['eligible_index'])
                            if record is None:
                                continue
                            single = generate_safe(generator, [c.messages(reader.read(task))])[0]
                            batched = record['attempts'][0]['generation']
                            if single['input_tokens'] != task['input_tokens']:
                                raise ValueError('batch1 comparison prompt length mismatch')
                            probes.append(dict(eligible_index=task['eligible_index'], single=single,
                                               batch=batched, tokens_equal=single['generated_token_ids'] == batched['generated_token_ids']))
                        if len(probes) == warmup:
                            break
                    b.write_json(probe_path, b.seal(dict(run_sha256=config['sha256'], probes=probes,
                        token_differences=sum(not p['tokens_equal'] for p in probes), semantic_review='REQUIRED_IF_DIFFERENT')))
                b.write_json(folder / 'startup_ready.json', dict(run_sha256=config['sha256'], rows_completed=len(records)))
                if wait_for_continue:
                    marker = Path(run_dir) / 'continue_workers.json'
                    while not marker.exists():
                        time.sleep(0.5)
                    if b.read_json(marker).get('run_sha256') != config['sha256']:
                        raise ValueError('coordinator continuation identity differs')
                released = True

            release_if_ready()
            for number, group in enumerate(groups):
                if number in completed:
                    continue
                if generator is None:
                    factory = generator_factory or (lambda: BatchQwen(config['model_dir'],
                        config['decoding']['max_input_tokens'], config['decoding']['max_new_tokens'], config['decoding']['seed']))
                    generator = factory()
                    b.write_json(folder / 'model_audit.json', dict(run_sha256=config['sha256'], **generator.audit))
                values = make_records(group, reader, generator, tokenizer, config['decoding']['max_attempts'])
                payload = b.seal(dict(format=c.FORMAT, run_sha256=config['sha256'], rank=rank, batch_id=number, records=values))
                path = folder / 'batches' / f'batch_{number:08d}.json'
                if path.exists():
                    raise ValueError('refusing to replace an immutable batch')
                c.write_json(path, payload)
                records.update({v['task']['eligible_index']: v for v in values})
                counts.update(v['status'] for v in values)
                b.write_json(folder / 'progress.json', dict(run_sha256=config['sha256'], rows_completed=len(records),
                    target_rows=len(tasks), counts=dict(counts),
                    seconds_this_worker=time.monotonic() - started))
                print(f'FULL_ROW rank={rank} rows={len(records)}/{len(tasks)} batch={number}', flush=True)
                release_if_ready()
            release_if_ready()
            if len(records) != len(tasks):
                raise ValueError('worker did not cover all prepared tasks')
            report = dict(status='WORKER_COMPLETE', run_sha256=config['sha256'], rank=rank,
                          rows=len(records), counts=dict(counts),
                          seconds_this_worker=time.monotonic() - started, model_loaded=generator is not None)
            b.write_json(folder / 'worker_report.json', report)
            return report
        except BaseException as exc:
            b.write_json(folder / 'worker_failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
            raise
