"""One CPU preparation pass: audit, real prompt lengths, eight fixed task files."""
from __future__ import annotations

from contextlib import ExitStack
import heapq
from pathlib import Path
import random
import time

from audiomcq_cot3 import audit, common as b, environment
from audiomcq_cot3.samsone_text import SamsoneText
from . import common as c


def check_parent(path, data_sha):
    seal, config = c.load_final(path)
    c.verify_ancestry(config, check_raw=True)
    if config['data_identity'] != data_sha:
        raise ValueError('repair source dataset/filter policy differs from the prior run')
    failed = set()
    for item in c.lines(Path(path) / 'failed.jsonl'):
        index = item['origin']['eligible_index']
        if item['cot3_status'] != 'FAILED' or index in failed:
            raise ValueError('invalid prior failed list')
        failed.add(index)
    if len(failed) != seal['counts'].get('FAILED', 0) or not failed:
        raise ValueError('repair requires a nonempty verified failure set')
    return dict(path=str(path), seal_sha256=seal['sha256'], run_sha256=config['sha256']), failed


def run(args, tokenizer=None, environment_report=None, samsone=None):
    start = time.monotonic()
    run_dir = args.run_dir
    with b.lock(run_dir.with_name(run_dir.name + '.prepare.lock')):
        if (run_dir / 'prepared.json').exists():
            config, prepared = c.load_run(run_dir, check_assets=True)
            for key in ('data_dir', 'audit_dir', 'model_dir', 'tokenizer_dir', 'repair_from'):
                value = getattr(args, key)
                if config[key] != (str(value) if value is not None else None):
                    raise ValueError('preparation path changed: ' + key)
            for key in ('batch_size', 'max_input_tokens', 'max_new_tokens', 'max_attempts', 'seed'):
                if config['decoding'][key] != getattr(args, key):
                    raise ValueError('preparation decoding changed: ' + key)
            audit.verify(args.audit_dir, args.data_dir)
            current = environment_report or environment.check(args.model_dir, args.tokenizer_dir)
            if current['status'] != 'CPU_READY' or current['checks'] != config['environment']['checks']:
                raise ValueError('selected dependency environment changed since preparation')
            return dict(status='PREPARED', run_dir=str(run_dir), target_rows=prepared['target_rows'], reused=True)
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError('incomplete/unknown preparation; preserve it and choose a new --run-dir')
        current = environment_report or environment.check(args.model_dir, args.tokenizer_dir)
        if current['status'] != 'CPU_READY':
            b.write_json(run_dir.with_name(run_dir.name + '.environment_failure.json'), current)
            raise RuntimeError('selected Qwen environment is incompatible; no GPU submitted')
        samsone = samsone or SamsoneText(args.tokenizer_dir)
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            manifest = audit.prepare(args.data_dir, args.audit_dir, args.seed)
            if manifest['status'] != 'AUDIT_PASS':
                raise ValueError('source audit failed; no GPU submitted')
            data_sha = c.data_identity(manifest)
            parent, wanted = None, None
            if args.repair_from is not None:
                parent, wanted = check_parent(args.repair_from, data_sha)
            config = b.seal(dict(format=c.FORMAT, source_identity=c.identity(), data_identity=data_sha,
                data_dir=str(args.data_dir), audit_dir=str(args.audit_dir), model_dir=str(args.model_dir),
                tokenizer_dir=str(args.tokenizer_dir), repair_from=str(args.repair_from) if args.repair_from else None,
                parent=parent, audit_sha256=manifest['sha256'], model_inventory=environment.model_inventory(args.model_dir),
                tokenizer_identity=samsone.identity, environment=current, world_size=c.WORLD,
                decoding=dict(batch_size=args.batch_size, max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens, max_attempts=args.max_attempts, seed=args.seed,
                    dtype='bfloat16', backend='transformers_sdpa', do_sample=False, num_beams=1,
                    use_cache=True, thinking=False, padding_side='left', window=256, step_body_limit=60),
                removed_final_sentence_policy='informational string; no source/step matching',
                shard_policy='eligible_index % 8; VALID only; no deduplication',
                weight_identity_policy='config/tokenizer hashes and shard size/mtime; no full weight-content hash'))
            c.write_json(run_dir / 'run_config.json', config)
            b.write_text(run_dir / 'prompt.txt', c.system_prompt())
            counts, lengths, eligible, target, over = [0] * c.WORLD, {}, 0, 0, 0
            reservoirs = {s: [] for s in b.SOURCES}
            seen = {s: 0 for s in b.SOURCES}
            rng = {s: random.Random(args.seed + n) for n, s in enumerate(b.SOURCES)}
            longest = []
            with ExitStack() as stack, c.SourceReader(args.data_dir) as reader:
                writers = [stack.enter_context(c.JsonWriter(c.rank_dir(run_dir, n) / 'tasks.jsonl')) for n in range(c.WORLD)]
                overflow = stack.enter_context(c.JsonWriter(run_dir / 'input_overflow.jsonl'))
                for entry in c.lines(args.audit_dir / 'index.jsonl'):
                    if entry['status'] != 'VALID':
                        continue
                    index = eligible
                    eligible += 1
                    if wanted is not None and index not in wanted:
                        continue
                    task = dict(eligible_index=index, rank=index % c.WORLD, source=entry)
                    row = reader.read(task)
                    msg = c.messages(row)
                    rendered = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    n = len(tokenizer(rendered, add_special_tokens=False)['input_ids'])
                    task.update(input_tokens=n, prompt_sha256=b.digest(msg))
                    writers[task['rank']].write(task)
                    counts[task['rank']] += 1
                    target += 1
                    bucket = str(n // 128 * 128)
                    lengths[bucket] = lengths.get(bucket, 0) + 1
                    if n > args.max_input_tokens:
                        over += 1
                        overflow.write(dict(task, limit=args.max_input_tokens))
                    source = entry['source_dataset']
                    seen[source] += 1
                    pool = reservoirs[source]
                    if len(pool) < 28:
                        pool.append(index)
                    else:
                        replacement = rng[source].randrange(seen[source])
                        if replacement < 28:
                            pool[replacement] = index
                    heapq.heappush(longest, (n, -index))
                    if len(longest) > 204:
                        heapq.heappop(longest)
                    if target % 10000 == 0:
                        print(f'FULL_PREPARE rows={target} overflow={over}', flush=True)
            if eligible != manifest['eligible_rows'] or (wanted is not None and target != len(wanted)) or not target:
                raise ValueError('eligible/repair task coverage differs from audit')
            review = {i for group in reservoirs.values() for i in group}
            for _, negative in sorted(longest, reverse=True):
                if len(review) >= min(200, target):
                    break
                review.add(-negative)
            report = dict(status='PREPARE_FAILED_INPUT_LENGTH' if over else 'PREPARED',
                          total_eligible=eligible, target_rows=target, filtered_rows=manifest['filtered_rows'],
                          input_overflow=over, input_length_histogram=lengths, rank_counts=counts,
                          seconds=time.monotonic() - start, audio_content_read=False, model_weights_loaded=False)
            b.write_json(run_dir / 'preparation_report.json', report)
            if over:
                raise ValueError('complete Qwen inputs exceed limit; see input_overflow.jsonl; no GPU submitted')
            # Recheck once on CPU; workers validate selected raw lines, not eight full scans.
            audit.verify(args.audit_dir, args.data_dir)
            if environment.model_inventory(args.model_dir) != config['model_inventory']:
                raise ValueError('model assets changed during preparation')
            if SamsoneText(args.tokenizer_dir).identity != samsone.identity:
                raise ValueError('tokenizer changed during preparation')
            if c.identity() != config['source_identity']:
                raise ValueError('code changed during preparation')
            prepared = b.seal(dict(format=c.FORMAT, run_sha256=config['sha256'], target_rows=target,
                total_eligible=eligible, review_indices=sorted(review),
                tasks=[dict(rank=n, count=counts[n], artifact=c.inventory(c.rank_dir(run_dir, n) / 'tasks.jsonl')) for n in range(c.WORLD)],
                prompt_artifact=c.inventory(run_dir / 'prompt.txt'),
                preparation_report_artifact=c.inventory(run_dir / 'preparation_report.json')))
            c.write_json(run_dir / 'prepared.json', prepared)
            return dict(report, run_dir=str(run_dir), reused=False)
        except BaseException as exc:
            b.write_json(run_dir / 'preparation_failure.json', dict(error=repr(exc), no_gpu_submitted=True))
            raise
