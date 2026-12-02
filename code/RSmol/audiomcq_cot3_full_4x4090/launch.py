"""One node, four isolated GPU processes; coordinate startup, stop peers on failure."""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from audiomcq_cot3 import audit, common as b
from . import common as c, merge


def run(args):
    config, prepared = c.load_run(args.run_dir, check_assets=True)
    if (args.run_dir / 'manifest.seal.json').exists():
        return merge.verify(args.run_dir)
    with b.lock(args.run_dir / 'launch.lock'):
        audit.verify(Path(config['audit_dir']), Path(config['data_dir']))
        import torch
        if torch.cuda.device_count() != c.WORLD:
            raise RuntimeError('full generation requires exactly four scheduler-visible GPUs')
        supplied = os.environ.get('CUDA_VISIBLE_DEVICES')
        devices = supplied.split(',') if supplied is not None else [str(n) for n in range(c.WORLD)]
        devices = [d.strip() for d in devices]
        if len(devices) != c.WORLD or len(set(devices)) != c.WORLD or not all(devices):
            raise ValueError('invalid scheduler CUDA_VISIBLE_DEVICES mapping')
        processes = []
        started = time.monotonic()
        before = 0
        for rank in range(c.WORLD):
            for path in c.batch_paths(c.rank_dir(args.run_dir, rank) / 'batches'):
                batch = b.read_json(path)
                b.unseal(batch)
                before += len(batch['records'])
        with ExitStack() as stack:
            try:
                for rank, device in enumerate(devices):
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONDONTWRITEBYTECODE='1',
                               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
                    output = stack.enter_context((c.rank_dir(args.run_dir, rank) / 'worker.log').open('ab'))
                    argv = [sys.executable, '-u', '-B', '-m', 'audiomcq_cot3_full_4x4090', 'worker',
                            '--run-dir', str(args.run_dir), '--rank', str(rank), '--wait-for-continue']
                    processes.append(subprocess.Popen(argv, cwd=str(c.ROOT), env=env, stdout=output, stderr=subprocess.STDOUT))
                released = False
                while True:
                    codes = [p.poll() for p in processes]
                    if any(code is not None and code != 0 for code in codes):
                        raise RuntimeError('GPU worker failed; see rank_XX/worker.log; committed batches are preserved')
                    if not released:
                        ready = []
                        for rank in range(c.WORLD):
                            path = c.rank_dir(args.run_dir, rank) / 'startup_ready.json'
                            if path.exists():
                                marker = b.read_json(path)
                                if marker.get('run_sha256') != config['sha256']:
                                    raise ValueError('worker startup identity changed')
                                ready.append(rank)
                        if len(ready) == c.WORLD:
                            b.write_json(args.run_dir / 'continue_workers.json', dict(run_sha256=config['sha256']))
                            released = True
                        elif time.monotonic() - started > args.startup_timeout:
                            raise TimeoutError('four-worker startup timed out; see individual worker logs')
                    if all(code == 0 for code in codes):
                        break
                    time.sleep(0.5)
                wall = time.monotonic() - started
                completed = sum(b.read_json(c.rank_dir(args.run_dir, rank) / 'worker_report.json')['rows'] for rank in range(c.WORLD))
                new = max(0, completed - before)
                b.write_json(args.run_dir / 'launch_timing.json', dict(run_sha256=config['sha256'],
                    generation_wall_seconds=wall, rows_completed=completed, new_rows_this_invocation=new,
                    new_rows_per_second=new / wall if wall else None, devices=devices))
            except BaseException as exc:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                b.write_json(args.run_dir / 'launch_failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
                raise
        return merge.run(args.run_dir)
