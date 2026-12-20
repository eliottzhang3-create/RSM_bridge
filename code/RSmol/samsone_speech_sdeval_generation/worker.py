"""Scheduled single-GPU generation; bind the allocated device before importing Torch."""
import argparse
import json
import os
from pathlib import Path
import time
import traceback
from . import config as c


def bind_gpu():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None or not visible.strip():
        visible = os.environ.get('GPU_DEVICE_ORDINAL')
    if visible is None or not visible.strip() or len(visible.split(',')) != 1 or visible == '-1':
        raise RuntimeError('expected exactly one scheduler allocated GPU in CUDA_VISIBLE_DEVICES or GPU_DEVICE_ORDINAL')
    os.environ['CUDA_VISIBLE_DEVICES'] = visible.strip()


def run(args, preflight, device='cuda:0'):
    from samsone_stage1.common import offline
    offline()
    from . import data, model, generation, storage
    from .preflight import binding
    output = args.output_dir
    with storage.lock(output/'.generation.lock'):
        completed, claimed = 0, False
        try:
            if preflight['binding']['source'] != c.source_identity():
                raise ValueError('source differs from CPU preflight; rerun submission from one synced checkout')
            catalog, dataset = data.prepare(args)
            instance, audit = model.construct(args, device=device)
            actual = binding(args, dataset, audit)
            if actual != preflight['binding'] or generation.prompt_audit(instance) != preflight['prompt']:
                raise ValueError('node model/data/assets/environment/protocol differs from CPU preflight')
            storage.bind(output, actual)
            claimed = True
            binding_sha = c.sha(actual)
            c.write_json(output/'model_audit.json', audit)
            journal = output/'raw_generations.jsonl'
            rows = storage.recover(journal, binding_sha, catalog)
            completed = reused = len(rows)
            for row in rows:
                storage.shared_inputs(args.output_root/'shared_inputs', row)
            print(json.dumps(dict(status='GENERATION_START', model=args.model, reused=reused, total=len(catalog))), flush=True)
            for entry in catalog[reused:]:
                path = data.check_audio(entry, args.root, args.prepared_dir)
                source_before = c.source_identity() if not rows else None
                generated = generation.generate(instance, path, first=not rows)
                if source_before is not None and source_before != c.source_identity():
                    raise ValueError('source changed during first-sample controls')
                data.check_audio(entry, args.root, args.prepared_dir)
                row = dict(row_index=entry['row_index'], utt_id=entry['utt_id'], source=entry['source'],
                    prepared_audio=entry['prepared_audio'], **generated)
                storage.shared_inputs(args.output_root/'shared_inputs', row)
                storage.append(journal, row, binding_sha)
                rows.append(row); completed = len(rows)
                c.write_json(output/'progress.json', dict(status='GENERATING', completed=completed, total=len(catalog),
                    reused_rows=reused, last_utt_id=row['utt_id'], updated_unix=time.time()))
                print(json.dumps(dict(status='PROGRESS', model=args.model, completed=completed, total=len(catalog),
                    seconds=round(row['generation_seconds'], 2), answer_status=row['answer_status'])), flush=True)
            if (actual['source'] != c.source_identity() or c.identity(args.checkpoint) != actual['checkpoint']
                    or c.identity(args.base_checkpoint)['sha256'] != actual['base_checkpoint_sha256']):
                raise ValueError('model/source changed during generation')
            # Recheck sealed soundfiles after a potentially long generation job.
            if data.prepare(args)[1] != dataset:
                raise ValueError('audio catalog changed during generation')
            report = storage.finalize(output, rows, catalog, binding_sha, audit)
            c.write_json(output/'progress.json', dict(status='GENERATION_PASS', completed=len(rows), total=c.ROWS,
                reused_rows=reused, newly_generated_rows=len(rows)-reused))
            (output/'failure.json').unlink(missing_ok=True)
            print(json.dumps(dict(report, output_dir=str(output), newly_generated_rows=len(rows)-reused)), flush=True)
            return report
        except BaseException as e:
            failure = output/'failure.json' if claimed else output.with_name(output.name+f'.failure-{os.getpid()}-{time.time_ns()}.json')
            c.write_json(failure, dict(status='FAILED', error=repr(e), completed=completed,
                traceback=traceback.format_exc(), action='keep output; resolve error and repeat same target command'))
            raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--config', type=Path, required=True)
    a = p.parse_args(argv)
    bind_gpu()
    from .preflight import load
    args, checked = load(a.config)
    run(args, checked)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
