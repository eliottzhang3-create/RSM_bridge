"""Disk-indexed exact coverage merge, optional immutable parent repair overlay."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from audiomcq_cot3 import audit, common as b
from audiomcq_cot3.samsone_text import SamsoneText
from . import common as c
from .worker import validate_record


def final_row(record, run, rank, batch_id, offset):
    row = dict(record['original_metadata'], cot3_status=record['status'], origin=record['task'],
               raw_reference=dict(run_dir=str(run), rank=rank, batch_id=batch_id, record_index=offset))
    if record['status'] == 'OK':
        row.update(cot_steps=record['steps'], removed_final_sentence=record['removed_final_sentence'])
    else:
        row.update(cot_steps=None, error=record['error'])
    return row


def verify(run_dir):
    config, prepared = c.load_run(run_dir, check_assets=True)
    audit.verify(Path(config['audit_dir']), Path(config['data_dir']))
    seal, _ = c.load_final(run_dir, check_raw=True)
    if seal['prepared_sha256'] != prepared['sha256']:
        raise ValueError('final preparation identity changed')
    c.verify_ancestry(config, check_raw=True)
    return dict(status=seal['status'], counts=seal['counts'], run_dir=str(run_dir), verified=True)


def run(run_dir, tokenizer=None):
    run_dir = Path(run_dir)
    with b.lock(run_dir / 'merge.lock'):
        if (run_dir / 'manifest.seal.json').exists():
            return verify(run_dir)
        config, prepared = c.load_run(run_dir, check_assets=True)
        manifest, _ = audit.verify(Path(config['audit_dir']), Path(config['data_dir']))
        if c.data_identity(manifest) != config['data_identity'] or manifest['eligible_rows'] != prepared['total_eligible']:
            raise ValueError('prepared source audit changed')
        tokenizer = tokenizer or SamsoneText(config['tokenizer_dir'])
        database = run_dir / ('merge_work_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '.sqlite')
        conn = sqlite3.connect(database)
        conn.execute('CREATE TABLE rows (idx INTEGER PRIMARY KEY, sample TEXT UNIQUE, task TEXT, output TEXT, updated INTEGER)')
        processed, attempts, retried, output_tokens = 0, 0, 0, 0
        calls, peak, generation_seconds = set(), {}, Counter()
        try:
            if config['parent']:
                parent_path = Path(config['parent']['path'])
                seal, parent_config = c.load_final(parent_path)
                if seal['sha256'] != config['parent']['seal_sha256'] or parent_config['data_identity'] != config['data_identity']:
                    raise ValueError('repair parent identity changed')
                for row in c.lines(parent_path / 'results.jsonl'):
                    task = row['origin']
                    conn.execute('INSERT INTO rows VALUES (?,?,?,?,0)',
                                 (task['eligible_index'], task['source']['sample_key'], json.dumps(task), json.dumps(row)))
            else:
                for rank in range(c.WORLD):
                    for task in c.lines(c.rank_dir(run_dir, rank) / 'tasks.jsonl'):
                        if task['rank'] != rank or task['eligible_index'] % c.WORLD != rank:
                            raise ValueError('task is in the wrong rank file')
                        conn.execute('INSERT INTO rows VALUES (?,?,?,NULL,0)',
                                     (task['eligible_index'], task['source']['sample_key'], json.dumps(task)))
            conn.commit()
            # Verify all expected rows against the frozen raw index, including reused parent rows.
            index = 0
            for entry in c.lines(Path(config['audit_dir']) / 'index.jsonl'):
                if entry['status'] != 'VALID':
                    continue
                found = conn.execute('SELECT task FROM rows WHERE idx=?', (index,)).fetchone()
                if found is None or b.parse_json(found[0])['source'] != entry:
                    raise ValueError('merged task/source order differs from source audit')
                index += 1
            if index != prepared['total_eligible'] or conn.execute('SELECT COUNT(*) FROM rows').fetchone()[0] != index:
                raise ValueError('merged task coverage is incomplete or has extra records')
            with c.SourceReader(config['data_dir']) as reader:
                catalog = []
                for rank in range(c.WORLD):
                    if (c.rank_dir(run_dir, rank) / 'worker.lock').exists():
                        raise RuntimeError('cannot merge while a GPU worker is active')
                    tasks = list(c.lines(c.rank_dir(run_dir, rank) / 'tasks.jsonl'))
                    available = {p.name: p for p in c.batch_paths(c.rank_dir(run_dir, rank) / 'batches')}
                    for number, group in enumerate(c.batches(tasks, config['decoding']['batch_size'])):
                        name = f'batch_{number:08d}.json'
                        if name not in available:
                            raise ValueError(f'missing immutable batch rank={rank} batch={number}')
                        path = available.pop(name)
                        raw = path.read_bytes()
                        batch = b.parse_json(raw.decode('utf-8'))
                        import hashlib
                        catalog.append(dict(path=path.relative_to(run_dir).as_posix(),
                                            artifact=dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())))
                        b.unseal(batch)
                        if (batch.get('run_sha256') != config['sha256'] or batch.get('rank') != rank or
                                batch.get('batch_id') != number or len(batch.get('records', [])) != len(group)):
                            raise ValueError('immutable batch identity/size mismatch during merge')
                        for offset, (task, record) in enumerate(zip(group, batch['records'])):
                            validate_record(record, task, reader, tokenizer, config)
                            current = conn.execute('SELECT task,output,updated FROM rows WHERE idx=?', (task['eligible_index'],)).fetchone()
                            if current is None or current[2] or b.parse_json(current[0])['source'] != task['source']:
                                raise ValueError('unknown/duplicate generation row')
                            if current[1] is not None and (not config['parent'] or b.parse_json(current[1])['cot3_status'] != 'FAILED'):
                                raise ValueError('repair attempted to replace a successful parent row')
                            row = final_row(record, run_dir, rank, number, offset)
                            conn.execute('UPDATE rows SET task=?,output=?,updated=1 WHERE idx=?',
                                         (json.dumps(task), json.dumps(row), task['eligible_index']))
                            processed += 1
                            attempts += len(record['attempts'])
                            retried += int(len(record['attempts']) > 1)
                            for attempt in record['attempts']:
                                generation = attempt['generation']
                                output_tokens += generation['output_tokens']
                                peak[str(rank)] = max(peak.get(str(rank), 0), generation.get('peak_allocated_bytes', 0))
                                key = (rank, generation.get('call_id', f'{number}:{offset}:{attempt["attempt"]}'))
                                if key not in calls:
                                    calls.add(key)
                                    generation_seconds[str(rank)] += generation.get('seconds', 0)
                    if available:
                        raise ValueError('unexpected extra batch ID during merge')
                    conn.commit()
                if processed != prepared['target_rows'] or conn.execute('SELECT COUNT(*) FROM rows WHERE output IS NULL').fetchone()[0]:
                    raise ValueError('full/repair generation coverage is incomplete')
                counts, sources, types, truncation = Counter(), {}, {}, Counter()
                reviews, review_ids = [], set(prepared['review_indices'])
                with ExitStack() as stack:
                    writers = {name: stack.enter_context(c.JsonWriter(run_dir / name))
                               for name in ('manifest.jsonl', 'results.jsonl', 'failed.jsonl', 'review_sample.jsonl')}
                    for number, encoded in conn.execute('SELECT idx,output FROM rows ORDER BY idx'):
                        row = b.parse_json(encoded)
                        original = reader.read(row['origin'])
                        if any(row.get(key) != value for key, value in original.items()):
                            raise ValueError('final metadata differs from original source')
                        status = row['cot3_status']
                        if status not in ('OK', 'FAILED'):
                            raise ValueError('unexpected final terminal status')
                        counts[status] += 1
                        sources.setdefault(row['source_dataset'], Counter())[status] += 1
                        types.setdefault(row['question_type'], Counter())[status] += 1
                        if status == 'OK':
                            if len(row['cot_steps']) != 3:
                                raise ValueError('final success does not have three steps')
                            for stage, step in zip(b.STAGES, row['cot_steps']):
                                expected = dict(stage=stage, **tokenizer.truncate(step['original_generated_text']))
                                if step != expected or not 1 <= step['tokens'] <= 60:
                                    raise ValueError('final step violates native token contract')
                                truncation[stage] += int(step['truncated'])
                            writers['manifest.jsonl'].write(row)
                        else:
                            writers['failed.jsonl'].write(row)
                        writers['results.jsonl'].write(row)
                        if number in review_ids:
                            writers['review_sample.jsonl'].write(row)
                            reviews.append(row)
                if sum(counts.values()) != prepared['total_eligible'] or len(reviews) != len(review_ids):
                    raise ValueError('final/review count invariant failed')
            preview = ['# AudioMCQ full generation review', '', 'Semantic fidelity requires human review.', '']
            for row in reviews:
                preview.extend(['## ' + row['origin']['source']['sample_key'], '', row['question'], '',
                                '**Choices:** ' + repr(row['choices']), '', '**Original CoT:**', '', row['unstructured_cot'], ''])
                if row['cot3_status'] == 'OK':
                    preview.extend(['**Removed sentence (reference only):** ' + row['removed_final_sentence'], ''])
                    for step in row['cot_steps']:
                        preview.extend([f'**{step["stage"]}: {step["tokens_before_truncation"]} → {step["tokens"]}**', '',
                                        step['original_generated_text'], '', '**Final:** ' + step['text'], ''])
                else:
                    preview.extend(['**FAILED:** ' + row['error'], ''])
            b.write_text(run_dir / 'preview.md', '\n'.join(preview))
            with c.JsonWriter(run_dir / 'raw_catalog.jsonl') as writer:
                for item in catalog:
                    writer.write(item)
            audit.verify(Path(config['audit_dir']), Path(config['data_dir']))
            c.load_run(run_dir, check_assets=True)
            if config['parent'] and c.load_final(config['parent']['path'])[0]['sha256'] != config['parent']['seal_sha256']:
                raise ValueError('repair parent changed while merging')
            timing = b.read_json(run_dir / 'launch_timing.json') if (run_dir / 'launch_timing.json').exists() else {}
            seconds = timing.get('generation_wall_seconds')
            status = 'FULL_PASS' if not counts['FAILED'] else 'COMPLETED_WITH_FAILURES'
            report = dict(status=status, raw_rows=manifest['rows'], filtered_rows=manifest['filtered_rows'],
                eligible_rows=prepared['total_eligible'], counts=dict(counts), processed_this_run=processed,
                reused_parent_rows=prepared['total_eligible'] - processed, source_counts=sources, question_types=types,
                truncated_steps_by_stage=dict(truncation), generation_attempts_this_run=attempts,
                retried_rows_this_run=retried, output_qwen_tokens_this_run=output_tokens,
                generation_call_seconds_by_rank=dict(generation_seconds), peak_allocated_bytes_by_rank=peak,
                generation_wall_seconds=seconds, rows_per_second_this_invocation=timing.get('new_rows_per_second'),
                throughput_scope='launcher invocation; includes startup comparison and resume validation, excludes CPU preparation/merge',
                performance_scope='this run only; prior repair history retained through immutable parent references',
                review_rows=len(reviews), semantic_fidelity='MANUAL_REVIEW_REQUIRED',
                removed_final_sentence_policy=config['removed_final_sentence_policy'], step_body_token_limit=60,
                coverage='EXACT_ONCE', audio_content_read=False, run_sha256=config['sha256'])
            b.write_json(run_dir / 'generation_report.json', report)
            seal = b.seal(dict(format=c.FORMAT, status=status, run_sha256=config['sha256'],
                prepared_sha256=prepared['sha256'], counts=dict(counts),
                artifacts={name: c.inventory(run_dir / name) for name in c.FINAL_FILES}))
            c.write_json(run_dir / 'manifest.seal.json', seal)
            conn.close()
            database.unlink()
            return dict(status=status, counts=dict(counts), run_dir=str(run_dir), processed_this_run=processed)
        finally:
            conn.close()
