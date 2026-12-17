"""Three-epoch native speech CoT+reply Stage2, with full-state resume."""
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
from .contract import (EPOCHS, RECIPE, WORLD_SIZE, SEED, MAX_GRAD_NORM, TASKS, EXPECTED_TASK_ROWS, code_identity, cursor, digest, geometry,
                       identity, load_sealed, lr_at, lrs_at, set_optimizer_lrs, write_json, PASSES)
from .data import AudioDataset, Records, collate, verify_index, verify_sources, source_manifests
from .model import build, frozen_digest, gradient_audit, source_probe, generation_probe
from .preflight import build_optimizer, environment_identity
from .staging import stage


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


def optimizer_update(ddp, batches, active, optimizer, device, *, detailed=False):
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)
    task_stats = torch.zeros(len(TASKS), 3, device=device, dtype=torch.float64)
    gate_sums = torch.zeros(PASSES, 5, device=device, dtype=torch.float64)
    gate_min = torch.full((PASSES,), float("inf"), device=device, dtype=torch.float64)
    gate_max = torch.full((PASSES,), -float("inf"), device=device, dtype=torch.float64)
    for micro, (batch, real) in enumerate(zip(batches, active)):
        count = torch.tensor(int(real), device=device)
        dist.all_reduce(count)
        if not count.item():
            raise ValueError("entirely empty accumulation microbatch")
        context = ddp.no_sync() if micro + 1 < len(batches) else nullcontext()
        with context:
            result = collective("native forward", lambda: ddp(move(batch, device)))
            loss = result["loss"]
            if real:
                task_stats += result["task_stats"]
                values = result["gate_stats"]
                gate_sums += values[:, [0, 1, 2, 5, 6]]
                gate_min = torch.minimum(gate_min, values[:, 3])
                gate_max = torch.maximum(gate_max, values[:, 4])
            factor = dist.get_world_size() / count.item() if real else 0.
            total_loss += loss.detach() * factor / len(batches)
            (loss * factor / len(batches)).backward()
    audit = collective("FP32 gradients", lambda: gradient_audit(ddp.module, detailed=detailed))
    def clip():
        norm = torch.nn.utils.clip_grad_norm_([p for p in ddp.module.parameters() if p.requires_grad],
                                             MAX_GRAD_NORM, error_if_nonfinite=True)
        after = gradient_audit(ddp.module)
        if after["l2"] > MAX_GRAD_NORM * (1 + 1e-5):
            raise ValueError("global gradient clipping failed")
        return float(norm), after
    before, after = collective("global norm clip", clip)
    audit.update(before_clip=before, after_clip=after["l2"], group_l2_after_clip=after["group_l2"],
                 clipped=before > MAX_GRAD_NORM, max_grad_norm=MAX_GRAD_NORM)
    optimizer.step()
    dist.all_reduce(total_loss)
    dist.all_reduce(task_stats)
    dist.all_reduce(gate_sums)
    dist.all_reduce(gate_min, op=dist.ReduceOp.MIN)
    dist.all_reduce(gate_max, op=dist.ReduceOp.MAX)
    gate_metrics = []
    for i in range(PASSES):
        total, squares, tokens, low, high = gate_sums[i].tolist()
        if tokens <= 0: raise ValueError("no real valid gate tokens in update")
        mean = total / tokens
        gate_metrics.append({"pass": i + 1, "valid_tokens": int(tokens), "mean": mean,
            "std": max(0., squares / tokens - mean * mean) ** .5, "min": float(gate_min[i]), "max": float(gate_max[i]),
            "fraction_below_0p05": low / tokens, "fraction_above_0p95": high / tokens})
    audit["gate_metrics"] = gate_metrics
    tasks = {task: {"loss": float(task_stats[i, 0] / task_stats[i, 1]) if task_stats[i, 1] else None,
                    "answer_tokens": int(task_stats[i, 1]), "rows": int(task_stats[i, 2])} for i, task in enumerate(TASKS)}
    return float(total_loss / dist.get_world_size()), audit, tasks


def epoch_order(rows, epoch):
    if not 0 <= epoch < EPOCHS:
        raise ValueError("Stage2 epoch index outside the three-epoch schedule")
    return torch.randperm(rows, generator=torch.Generator().manual_seed(SEED + epoch)).tolist()


def backward_probe(model, batch, optimizer, device):
    """Real microbatch backwards without changing parameters, moments or LR."""
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        result = model(move(batch, device))
        result["loss"].backward()
        gradients = gradient_audit(model, detailed=True)
        return {"loss": float(result["loss"].detach()), "gradient_roles": gradients["roles"],
                "gradient_group_l2": gradients["group_l2"],
                "microbatch": int(batch["task_ids"].numel()),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "optimizer_moments_materialized": bool(optimizer.state), "optimizer_advanced": False}
    finally:
        optimizer.zero_grad(set_to_none=True)


def execute(config, device, *, stage_root=None, stage_token=None, model_bundle=None, stop_after=None):
    """model_bundle/stop_after are explicit CPU test injection points, never CLI options."""
    rank, world = dist.get_rank(), dist.get_world_size()
    contract, run = config["contract"], Path(config["output_root"]) / "formal"
    g = contract["geometry"]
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
    records, pool, prefetch_pool = None, None, None
    try:
        def verify_inputs():
            if rank == 0:
                if code_identity() != contract["code"]:
                    raise ValueError("training code changed after admission")
                data, audio = source_manifests(config["data_dir"], config["audio_dir"])
                index = verify_sources(config["index_dir"])
                if (data["manifest_sha256"] != contract["dataset_seal"] or audio["manifest_sha256"] != contract["audio_seal"]
                        or index["seal_sha256"] != contract["index_seal"]):
                    raise ValueError("dataset/index changed after admission")
                if model_bundle is None:
                    if (environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]
                            or identity(config["base_checkpoint"]) != contract["base_initialization"]):
                        raise ValueError("environment/initialization changed after admission")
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
            staged = collective("copy and SHA-check all unique audio before training", lambda:
                stage(config["index_dir"], stage_root, stage_token, config["stage_workers"]) if rank == 0 else None)
            if rank == 0:
                print(json.dumps({"event": "STAGING_ALL_RANKS_READY", **staged}), flush=True)
        model, instance, model_audit = collective("complete FP32 initialization", lambda:
            build(SimpleNamespace(**config), device) if model_bundle is None else model_bundle)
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
        if config.get("resume_checkpoint"):
            def restore():
                path = Path(config["resume_checkpoint"])
                if model_bundle is None and identity(path) != config["resume_identity"]:
                    raise ValueError("resume checkpoint content changed after admission")
                if any(int(p.stem.rsplit("-", 1)[1]) > config["resume_step"] for p in path.parent.glob("model--step-*.ckpt")):
                    raise ValueError("newer checkpoint appeared after CPU admission")
                saved = torch.load(config["resume_checkpoint"], map_location="cpu", weights_only=True)
                if model_bundle is None and identity(path) != config["resume_identity"]:
                    raise ValueError("resume checkpoint changed while loading")
                position = checkpoint.validate(saved, model, optimizer, contract)
                model.load_state_dict(saved["state_dict"], strict=True)
                optimizer.load_state_dict(saved["optimizer"])
                return position, saved["random_state_by_rank"][rank]
            step, resumed_rng = collective("full-state restore", restore)
            if step != config["resume_step"]:
                raise ValueError("admission/resume cursor mismatch")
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
                # Unfreezing Whisper adds activation memory before pooling.
                # Exercise the actual training microbatch on each task's
                # longest retained sequence in this same allocation/job.
                for task in TASKS:
                    item = dataset[records.seal["probe_rows"][task + ":longest"]]
                    batch = collate([item] * g["microbatch"], tokenizer)
                    result[task + ":backward"] = backward_probe(model, batch, optimizer, device)
                    print(json.dumps({"event": "AUDIO_LAST2_BACKWARD_PROBE_PASS", "task": task,
                                      **result[task + ":backward"]}), flush=True)
            return result
        audits = collective("source probes", probes)
        checkpoint.restore_rng(saved_rng, device)
        ddp = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                      broadcast_buffers=False, find_unused_parameters=False)
        # DDP broadcasts rank0 initialization; rank-specific dropout starts here.
        if resumed_rng is not None:
            checkpoint.restore_rng(resumed_rng, device)
        pool = ThreadPoolExecutor(max_workers=config["loader_workers"])
        prefetch_pool = ThreadPoolExecutor(max_workers=1)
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
            def decode_window(window):
                indices = update_indices(order, window, rank, g)
                # Explicit zero-loss placeholders let empty tail ranks take
                # part in the same DDP backwards without adding training rows.
                unique = list(dict.fromkeys(i for ids in indices for i in (ids or [0])))
                loaded = dict(zip(unique, pool.map(dataset.__getitem__, unique)))
                return [collate([loaded[i] for i in (ids or [0])], tokenizer) for ids in indices]
            pending = prefetch_pool.submit(decode_window, start_update)
            for update in range(start_update, g["steps_per_epoch"]):
                window_started = time.perf_counter()
                indices = update_indices(order, update, rank, g)
                wait_started = time.perf_counter()
                batches = collective("prefetched audio decode window", pending.result)
                wait_seconds = time.perf_counter() - wait_started
                if update + 1 < g["steps_per_epoch"]:
                    pending = prefetch_pool.submit(decode_window, update + 1)
                used_lr = lr_at(step, g)
                used_lrs = lrs_at(step, g)
                if any(group["lr"] != used_lrs[group["name"]] for group in optimizer.param_groups):
                    raise ValueError("actual optimizer LR differs from update schedule")
                compute_started = time.perf_counter()
                loss, gradients, task_metrics = optimizer_update(ddp, batches, [bool(x) for x in indices], optimizer,
                                                   device, detailed=step == start_step)
                times = torch.tensor([wait_seconds, time.perf_counter() - compute_started,
                                      time.perf_counter() - window_started], device=device)
                dist.all_reduce(times, op=dist.ReduceOp.MAX)
                if step == start_step:
                    write_json(run / f"first_gradient_rank{rank}.json", gradients)
                step += 1
                next_lrs = set_optimizer_lrs(optimizer, step, g)
                actual = [i for ids in indices for i in ids]
                seen.extend(actual)
                consumed += len(actual)
                record = {"step": step, "epoch": current_epoch + 1, "epoch_update": update + 1,
                          "total_steps": g["total_steps"], "loss": loss, "lr_used": used_lr,
                          "lr_next": lr_at(step, g), "gradient_l2": gradients["l2"],
                          "lr_used_by_group": used_lrs, "lr_next_by_group": next_lrs,
                          "gradient_group_l2": gradients["group_l2"],
                          "gradient_group_l2_after_clip": gradients["group_l2_after_clip"],
                          "gate_metrics": gradients["gate_metrics"],
                          "gradient_l2_after_clip": gradients["after_clip"], "gradient_clipped": gradients["clipped"],
                          "task_metrics": task_metrics, "data_wait_seconds": float(times[0]),
                          "compute_seconds": float(times[1]), "window_seconds": float(times[2]),
                          "rows_per_second": min(g["global_batch_size"], g["rows"]-update*g["global_batch_size"]) / max(float(times[2]), 1e-9),
                          "effective_global_batch": min(g["global_batch_size"], g["rows"]-update*g["global_batch_size"]),
                          "audio_read_mode": "local" if dataset.local else "shared"}
                def journal():
                    if rank == 0:
                        with (run / "metrics.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
                            handle.write(json.dumps(record) + "\n")
                            handle.flush()
                            os.fsync(handle.fileno())
                        if step % 25 == 0 or step == g["total_steps"]:
                            print(json.dumps(record), flush=True)
                collective("durable metrics", journal)
                if step in g["checkpoint_steps"]:
                    def frozen_check():
                        model.audit()
                        if frozen_digest(model) != initial_frozen:
                            raise ValueError("frozen encoder/SEP state changed")
                    collective("frozen state", frozen_check)
                    states = [None] * world
                    dist.all_gather_object(states, checkpoint.rng_state(device))
                    def publish_checkpoint():
                        if rank == 0:
                            value = checkpoint.payload(model, optimizer, contract, step, states, initial_frozen)
                            checkpoint.validate(value, model, optimizer, contract, allow_complete=True)
                            checkpoint.save(run / "checkpoints" / f"model--step-{step}.ckpt", value)
                    collective("checkpoint publish", publish_checkpoint)
                if stop_after is not None and step >= stop_after:
                    return {"status": "INTERRUPTED_TEST", "step": step}
            expected = [i for u in range(start_update, g["steps_per_epoch"])
                        for ids in update_indices(order, u, rank, g) for i in ids]
            if seen != expected or len(seen) != len(set(seen)):
                raise ValueError("epoch rank coverage differs from exact no-replacement plan")
            write_json(run / f"epoch{current_epoch+1}_rank{rank}_from{start_update}.json",
                       {"status": "PASS", "rows": len(seen), "unique_rows": len(set(seen)), "coverage_sha256": digest(seen)})
        if step != g["total_steps"]:
            raise ValueError("wrong three-epoch Stage2 horizon")
        def final():
            model.audit()
            if frozen_digest(model) != initial_frozen:
                raise ValueError("frozen state changed")
            if rank == 0:
                verify_inputs()
                path = run / "checkpoints" / f"model--step-{step}.ckpt"
                saved = torch.load(path, map_location="cpu", weights_only=True)
                checkpoint.validate(saved, model, optimizer, contract, allow_complete=True)
                for name, value in model.state_dict().items():
                    if not torch.equal(value.detach().cpu(), saved["state_dict"][name]):
                        raise ValueError(f"final saved value differs: {name}")
                generated = {}
                if model_bundle is None:
                    rng = checkpoint.rng_state(device)
                    model.eval()
                    try:
                        for task in TASKS:
                            batch = move(collate([dataset[records.seal["probe_rows"][task]]], tokenizer), device)
                            generated[task] = generation_probe(model, batch, tokenizer, max_new_tokens=256)
                            print(json.dumps({"event": "STAGE2_GENERATION_DIAGNOSTIC", "dataset": task, **generated[task]}), flush=True)
                    finally:
                        model.train()
                        checkpoint.restore_rng(rng, device)
                    write_json(run / "generation_sanity.json", generated)
                write_json(run / "training_report.json", {"status": "PASS", "route": RECIPE["route"],
                    "geometry": g, "optimizer_steps": step, "checkpoint": str(path), "checkpoint_reload": "PASS",
                    "epochs": EPOCHS, "complete_epoch_coverage": True, "dataset_rows": g["rows"],
                    "total_training_rows": EPOCHS*g["rows"], "frozen_sha256": initial_frozen,
                    "task_rows": records.seal["source_counts"], "staging_files": records.seal["staging_files"],
                    "staging_total_bytes": records.seal["staging_total_bytes"], "epoch_shuffle": "seed+epoch exact permutation",
                    "generation_sanity": generated, "source_stage1": contract.get("source_stage1"),
                    "precision": "float32", "contract_sha256": digest(contract)})
        collective("final checkpoint reload", final)
        if rank == 0:
            print(json.dumps({"event": "TRAINING_PASS", "report": str(run / "training_report.json")}), flush=True)
        return {"status": "PASS", "step": step, "new_rank_rows": consumed}
    finally:
        if prefetch_pool is not None:
            prefetch_pool.shutdown(wait=True, cancel_futures=True)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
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
    if (config["contract"]["geometry"] != geometry(sum(EXPECTED_TASK_ROWS.values()))
            or config["contract"]["recipe"] != RECIPE):
        raise ValueError("production requires fixed 8-GPU/micro2/GA8 recipe")
    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE or not torch.cuda.is_available():
        raise RuntimeError("use the 8-GPU vc wrapper for production training")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(hours=6))
    try:
        execute(config, device, stage_root=args.stage_root, stage_token=args.stage_token)
    except Exception:
        report_failure(config, dist.get_rank(), traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
