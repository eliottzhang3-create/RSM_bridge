"""Isolated 1000-update model-initialized diagnostic; never saves checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import checkpoint
from .contract import (EPOCHS, RECIPE, WORLD_SIZE, SEED, code_identity, cursor, digest, geometry,
                       identity, load_sealed, lrs_at, lr_at, write_json)
from .data import AudioDataset, Records, collate, verify_index
from .model import build, frozen_digest, gradient_audit, source_probe
from .preflight import build_optimizer, environment_identity
from .staging import Stager


def collective(label, function):
    result, error = None, None
    try:
        result = function()
    except Exception:
        error = traceback.format_exc()
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"{label} failed collectively: {errors}")
    return result


def update_indices(order, update, rank, g):
    chunk = order[update * g["global_batch_size"]:(update + 1) * g["global_batch_size"]]
    local = chunk[rank::g["world_size"]]
    count = (len(chunk) + g["world_size"] * g["microbatch"] - 1) // (g["world_size"] * g["microbatch"])
    return [local[i*g["microbatch"]:(i+1)*g["microbatch"]] for i in range(count)]


def move(batch, device):
    return {key: {k: v.to(device) for k, v in value.items()} if isinstance(value, dict)
            else value.to(device) for key, value in batch.items()}


def original_optimizer_update(ddp, batches, active, optimizer, device, *, detailed=False):
    from .loss import objective
    from .contract import PASSES, LETTER_WEIGHTS, TEXT_BETA
    if len(batches) != len(active) or not batches:
        raise ValueError('nonempty aligned accumulation window required')
    # Count from CPU masks before any forward/backward. DDP averages gradients;
    # world/N and world/U exactly cancel that average, with no extra GA divide.
    local_n = sum(b['response_mask_batch'].shape[0] for b, real in zip(batches, active) if real)
    local_u = sum(int(b['response_mask_batch'].sum())-b['response_mask_batch'].shape[0]
                  for b, real in zip(batches, active) if real)
    counts = torch.tensor([local_n, local_u], device=device, dtype=torch.long)
    dist.all_reduce(counts)
    n, u = counts.tolist()
    if n <= 0 or u < 0:
        raise ValueError('global update requires real samples and nonnegative remaining token count')
    optimizer.zero_grad(set_to_none=True)
    metric_start = PASSES + 1
    ratio_start = metric_start + PASSES*5
    ratio_count_start = ratio_start + PASSES - 1
    totals = torch.zeros(ratio_count_start + PASSES - 1, device=device, dtype=torch.float64)
    for micro, (batch, real) in enumerate(zip(batches, active)):
        context = ddp.no_sync() if micro + 1 < len(batches) else nullcontext()
        with context:
            terms = collective('two-exit forward', lambda: ddp(move(batch, device)))
            value = objective(terms, n, u, dist.get_world_size(), real)
            if real:
                v = torch.cat((terms['letter_sums'].detach(), terms['text_sum'].detach()[None],
                    terms['raw_metrics_sums'].flatten(), terms['ratio_sums'], terms['ratio_counts']))
                totals += v.double()
            value.backward()
    audit = collective('FP32 gradients', lambda: gradient_audit(ddp.module, detailed=detailed))
    optimizer.step()
    dist.all_reduce(totals)
    letter_ce = (totals[:PASSES]/n).tolist()
    text_ce = float(totals[PASSES]/max(u, 1))
    letter_loss = sum(w*v for w, v in zip(LETTER_WEIGHTS, letter_ce))
    raw = (totals[metric_start:ratio_start].reshape(PASSES, 5)/n).tolist()
    ratios = [float(totals[ratio_start+i]/totals[ratio_count_start+i])
              if totals[ratio_count_start+i] > 0 else None for i in range(PASSES - 1)]
    split = dict(letter_ce_by_exit=letter_ce, letter_loss=letter_loss, text_loss=text_ce,
        actual_samples=n, actual_remaining_tokens=u,
        raw_metrics_by_exit={f'T{i+1}': dict(zip(('centered_norm_mean','option_mean','label_mass_mean',
            'first_letter_accuracy','small_norm_fraction'), row)) for i, row in enumerate(raw)},
        raw_norm_ratio_mean=dict(zip(('T2/T1',), ratios)))
    return letter_loss + TEXT_BETA*text_ce, audit, split


def optimizer_update(ddp, batches, active, optimizer, device, *, detailed=False):
    from .metrics import size, summarize
    enabled = getattr(ddp.module, 'diagnostic_enabled', False)
    totals = torch.zeros(size(2), device=device, dtype=torch.float64)
    # Wrap this instance only, and always remove the observer even on failure.
    state = {'micro': 0}
    def observed(_module, _args, _output):
        micro = state['micro']; state['micro'] += 1
        value = getattr(ddp.module, '_diagnostic_sums', None)
        if enabled:
            if value is None:
                raise ValueError('missing current-microbatch option diagnostics')
            if active[micro]:
                totals.add_(value)
        ddp.module._diagnostic_sums = None
    handle = ddp.module.register_forward_hook(observed) if enabled else None
    try:
        result = original_optimizer_update(ddp, batches, active, optimizer, device, detailed=detailed)
    finally:
        if handle is not None: handle.remove()
        ddp.module._diagnostic_sums = None
    if enabled:
        if state['micro'] != len(batches):
            raise ValueError('diagnostic microbatch coverage mismatch')
        dist.all_reduce(totals)
        ddp.module.last_diagnostic = summarize(totals, 2)
    else:
        ddp.module.last_diagnostic = None
    return result


def epoch_order(rows, epoch):
    return torch.randperm(rows, generator=torch.Generator().manual_seed(SEED + epoch)).tolist()


def execute(config, device, *, stage_root=None, stage_token=None, model_bundle=None, stop_after=None):
    """model_bundle/stop_after are explicit CPU test injection points, never CLI options."""
    rank, world = dist.get_rank(), dist.get_world_size()
    contract, run = config["contract"], Path(config["output_root"]) / "formal"
    g = contract["geometry"]
    from .protocol import UPDATES, INTERVAL, execution
    if contract.get('execution') != execution('loop_orthograd'):
        raise ValueError('wrong diagnostic execution contract')
    budget = UPDATES
    if stop_after is not None:  # CPU fixture only; never a production CLI flag.
        budget = stop_after
    if config.get('resume_checkpoint'):
        raise ValueError('this experiment initializes model weights only')
    if world != g["world_size"] or contract["code"] != code_identity() or contract["recipe"] != RECIPE:
        raise ValueError("training launch/code/recipe differs from CPU admission")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(SEED + rank)
    records, stager, pool = None, None, None
    try:
        def verify_inputs():
            if rank == 0:
                if code_identity() != contract["code"]:
                    raise ValueError("training code changed after admission")
                from samsone_s2_data_prepare.prepare import verify_dataset
                data = verify_dataset(config["data_dir"])
                index = verify_index(config["index_dir"])
                if data["seal_sha256"] != contract["dataset_seal"] or index["seal_sha256"] != contract["index_seal"]:
                    raise ValueError("dataset/index changed after admission")
                if model_bundle is None:
                    if environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]:
                        raise ValueError("environment/initialization changed after admission")
                    from .source_identity import checkpoint_identity
                    checkpoint_identity(config['source_checkpoint'], 'loop_orthograd', contract['source']['identity'])
                    for path, entry in contract["assets"].items():
                        if identity(path) != entry:
                            raise ValueError(f"model configuration asset changed: {path}")
                    from mizar_s3_data_prepare.io_utils import sha256_file
                    tokens = {p.name: sha256_file(p) for p in sorted(Path(config["text_model_dir"]).glob("*.json"))}
                    if tokens != index["binding"]["tokenizer_files"]:
                        raise ValueError("tokenizer assets changed after indexing")
        collective("GPU-node admission", verify_inputs)
        records = collective("index mmap", lambda: Records(config["index_dir"]))
        if len(records) != g["rows"]:
            raise ValueError("geometry/index row count mismatch")
        if stage_root is not None:
            stager = collective("start raw copy", lambda: Stager(records, stage_root, stage_token,
                                config["stage_workers"]) if rank == 0 else None)
        model, instance, model_audit = collective("complete FP32 initialization", lambda:
            build(SimpleNamespace(**config), device) if model_bundle is None else model_bundle)
        if model_bundle is None and model_audit['source'] != contract['source']:
            raise ValueError('restored source does not match CPU admission')
        # The shared offline constructor deliberately seeds all models alike.
        # Start rank-specific training/dropout RNG after that construction.
        random.seed(SEED + rank)
        np.random.seed(SEED + rank)
        torch.manual_seed(SEED + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(SEED + rank)
        initial_frozen = frozen_digest(model)
        optimizer = build_optimizer(model, g)
        step, resumed_rng = 0, None
        start_step = step
        collective("create run", lambda: run.mkdir(parents=True, exist_ok=True) if rank == 0 else None)
        collective("journal recovery", lambda: checkpoint.recover_metrics(run / "metrics.jsonl", step) if rank == 0 else None)
        dataset = AudioDataset(records, instance, stage_root)
        tokenizer = instance.model.text_model.tokenizer
        # Functional probes use each retained source, preserving training RNG.
        saved_rng = checkpoint.rng_state(device)
        def probes():
            result = {}
            if rank == 0:
                model.eval()
                try:
                    for source, index in records.seal["probe_rows"].items():
                        batch = move(collate([dataset[index]], tokenizer), device)
                        result[source] = source_probe(model, batch)
                        print(json.dumps({"event": "SOURCE_PROBE_PASS", "source": source, **result[source]}), flush=True)
                finally:
                    model.train()
            return result
        audits = collective("source probes", probes)
        checkpoint.restore_rng(saved_rng, device)
        ddp = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      broadcast_buffers=False, find_unused_parameters=False)
        # DDP broadcasts rank0 initialization; rank-specific dropout starts here.
        if resumed_rng is not None:
            checkpoint.restore_rng(resumed_rng, device)
        pool = ThreadPoolExecutor(max_workers=config["loader_workers"])
        if rank == 0:
            write_json(run / f"attempt-{time.time_ns()}.json", config)
            write_json(run / "config_audit.json", {"status": "READY", "geometry": g, "source_probes": audits,
                "model": model_audit, "trainability": model.audit(), "frozen_sha256": initial_frozen,
                "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False})
            (run / "trainable_params.txt").write_text("\n".join(f"{n}\t{p.numel()}\t{list(p.shape)}"
                for n, p in model.named_parameters() if p.requires_grad) + "\n", encoding="utf-8")
        epoch, offset = cursor(step, g)
        consumed = 0
        for current_epoch in range(epoch, EPOCHS):
            order = epoch_order(g["rows"], current_epoch)
            seen = []
            start_update = offset if current_epoch == epoch else 0
            for update in range(start_update, g["steps_per_epoch"]):
                update_started = time.monotonic()
                if stager is not None or stage_root is not None:
                    state = [None]
                    if rank == 0:
                        state[0] = {"complete": stager.complete, "error": stager.error}
                    dist.broadcast_object_list(state, src=0)
                    if state[0]["error"]:
                        raise RuntimeError(f"raw-copy producer failed: {state[0]['error']}")
                    if state[0]["complete"] and not dataset.local:
                        dataset.local = True
                        if rank == 0:
                            print(json.dumps({"event": "AUDIO_READ_SWITCH", "step": step, "to": "job_tmpfs"}), flush=True)
                indices = update_indices(order, update, rank, g)
                def decode_window():
                    # Empty rank/micro participates through an explicit zero-loss
                    # context; it never contributes a training row or denominator.
                    unique = list(dict.fromkeys(i for ids in indices for i in (ids or [0])))
                    loaded = dict(zip(unique, pool.map(dataset.__getitem__, unique)))
                    return [collate([loaded[i] for i in (ids or [0])], tokenizer) for ids in indices]
                batches = collective("audio decode window", decode_window)
                used_lrs = lrs_at(step, g)
                used_lr = used_lrs["other"]
                if any(group["lr"] != used_lrs[group["lr_group"]] for group in optimizer.param_groups):
                    raise ValueError("actual optimizer LR differs from update schedule")
                model.diagnostic_enabled = (step + 1) % INTERVAL == 0
                loss, gradients, split = optimizer_update(ddp, batches, [bool(x) for x in indices], optimizer,
                                                   device, detailed=step == start_step)
                performance = torch.tensor([time.monotonic()-update_started,
                    torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0],
                    device=device, dtype=torch.float64)
                dist.all_reduce(performance, op=dist.ReduceOp.MAX)
                seconds, peak_memory = performance.tolist()
                if step == start_step:
                    write_json(run / f"first_gradient_rank{rank}.json", gradients)
                step += 1
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step, g, group["lr_group"])
                actual = [i for ids in indices for i in ids]
                seen.extend(actual)
                consumed += len(actual)
                record = {"step": step, "epoch": current_epoch + 1, "epoch_update": update + 1,
                          "total_steps": g["total_steps"], "loss": loss, **split, "lr_used": used_lr,
                          "update_seconds_max_rank": seconds,
                          "samples_per_second": split['actual_samples']/seconds,
                          "remaining_tokens_per_second": split['actual_remaining_tokens']/seconds,
                          "peak_cuda_allocated_bytes_max_rank": int(peak_memory),
                          "lr_next": lr_at(step, g), "gradient_l2": gradients["l2"],
                          "lr_used_by_group": used_lrs, "lr_next_by_group": lrs_at(step, g),
                          "effective_global_batch": min(g["global_batch_size"], g["rows"]-update*g["global_batch_size"]),
                          "audio_read_mode": "local" if dataset.local else "shared"}
                record.update(experiment='loop_orthograd', source_step=12789, lr_horizon_steps=g['total_steps'],
                    total_steps=budget, metric_timing='train_forward_before_optimizer_update',
                    option_diagnostic=model.last_diagnostic,
                    current_batch_sha256=digest(order[update*g['global_batch_size']:(update+1)*g['global_batch_size']]))
                def journal():
                    if rank == 0:
                        if step % INTERVAL != 0:
                            return
                        with (run / "metrics.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
                            handle.write(json.dumps(record) + "\n")
                            handle.flush()
                            os.fsync(handle.fileno())
                        if step % 25 == 0 or step == g["total_steps"]:
                            print(json.dumps(record), flush=True)
                collective("durable metrics", journal)
                if step >= budget:
                    expected = [i for u in range(start_update, update+1)
                                for ids in update_indices(order, u, rank, g) for i in ids]
                    if seen != expected or len(seen) != len(set(seen)):
                        raise ValueError('diagnostic current-epoch coverage mismatch')
                    def stop_copy():
                        if rank == 0 and stager is not None:
                            stager.close()
                            if stager.error:
                                raise RuntimeError('raw-copy producer failed: ' + stager.error)
                    collective('stop optional background raw copy', stop_copy)
                    coverage = [None] * world
                    dist.all_gather_object(coverage, dict(rank=rank, rows=consumed, sha256=digest(seen)))
                    def finish():
                        model.audit()
                        if frozen_digest(model) != initial_frozen:
                            raise ValueError('frozen source values changed')
                        if rank == 0:
                            verify_inputs()
                            rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text(encoding='utf8').splitlines()]
                            if [r['step'] for r in rows] != list(range(INTERVAL, budget+1, INTERVAL)):
                                raise ValueError('diagnostic journal intervals incomplete')
                            report = dict(status='PASS', experiment=record['experiment'], optimizer_steps=step,
                                source_step=12789, source=contract['source'], geometry=g,
                                lr_horizon_steps=g['total_steps'], checkpoint_saved=False,
                                precision='float32', diagnostic_records=len(rows), interval=INTERVAL,
                                consumed_samples=sum(x['rows'] for x in coverage), rank_coverage=coverage,
                                complete_epoch_coverage=False, execution_budget_complete=True,
                                frozen_sha256=initial_frozen, contract_sha256=digest(contract))
                            write_json(run/'training_report.json', report)
                            print(json.dumps(dict(event='DIAGNOSTIC_PASS', **report)), flush=True)
                    collective('diagnostic budget completion', finish)
                    return dict(status='PASS', step=step)
            expected = [i for u in range(start_update, g["steps_per_epoch"])
                        for ids in update_indices(order, u, rank, g) for i in ids]
            if seen != expected or len(seen) != len(set(seen)):
                raise ValueError("epoch rank coverage differs from exact no-replacement plan")
            write_json(run / f"epoch{current_epoch+1}_rank{rank}_from{start_update}.json",
                       {"status": "PASS", "rows": len(seen), "unique_rows": len(set(seen)), "coverage_sha256": digest(seen)})
        raise ValueError('training horizon exhausted before diagnostic budget')
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if stager is not None:
            stager.close()
        if records is not None:
            records.close()


def report_failure(config, rank, failure_traceback):
    """A diagnostic-write error must never hide the original training error."""
    path = Path(config["output_root"]) / "formal" / f"failure_rank{rank}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"status": "FAILED", "rank": rank, "traceback": failure_traceback})
        return path
    except Exception as error:
        print(f"[samsone-ft] failure report could not be written: {path}: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stage-root", required=True)
    p.add_argument("--stage-token", required=True)
    args = p.parse_args()
    config = load_sealed(args.config)
    if config["contract"]["geometry"] != geometry(config["contract"]["geometry"]["rows"]):
        raise ValueError("production requires fixed 8-GPU/micro2/GA4 recipe")
    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE or not torch.cuda.is_available():
        raise RuntimeError("use the 8-GPU vc wrapper for production training")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        execute(config, device, stage_root=args.stage_root, stage_token=args.stage_token)
    except Exception:
        report_failure(config, dist.get_rank(), traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
