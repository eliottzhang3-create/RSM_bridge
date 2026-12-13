"""Exact one-epoch three-exit LogitNorm BF16 Eureka DDP trainer, including full-state resume."""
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


def optimizer_update(ddp, batches, active, optimizer, device, *, detailed=False):
    optimizer.zero_grad(set_to_none=True)
    from .loss import objective
    from .contract import LETTER_WEIGHTS,TEXT_BETA
    # Both denominators cover this ENTIRE update, all ranks and all real GA
    # microbatches. Dummy empty-rank forwards have exactly zero contribution.
    counts = torch.tensor([sum(int(real) for real in active),
        sum((int((batch['labels'] != -100).sum())-1)*int(real)
            for batch,real in zip(batches,active))],device=device,dtype=torch.long)
    dist.all_reduce(counts)
    samples,tokens = (int(v) for v in counts)
    if samples <= 0 or tokens <= 0:raise ValueError('empty global split-loss denominators')
    sums = torch.zeros(4,device=device,dtype=torch.float32)
    metrics = torch.zeros((3,5),device=device,dtype=torch.float32)
    for micro,(batch,real) in enumerate(zip(batches,active)):
        context = ddp.no_sync() if micro+1 < len(batches) else nullcontext()
        with context:
            terms = collective('native three-exit forward',lambda:ddp(move(batch,device)))
            objective(terms,samples,tokens,world=dist.get_world_size(),real=real).backward()
        if real:
            sums[:3] += terms['letter_sums'].detach()
            sums[3] += terms['text_sum'].detach()
            metrics += terms['raw_metrics_sums'].detach()
    audit = collective("FP32 new-parameter gradients", lambda: gradient_audit(ddp.module, detailed=detailed))
    def clip():
        norm = torch.nn.utils.clip_grad_norm_([p for p in ddp.module.parameters() if p.requires_grad],
                                            RECIPE["gradient_clipping"], error_if_nonfinite=True)
        return float(norm)
    audit["pre_clip_l2"] = collective("clip added gradients", clip)
    audit["clip_max_norm"] = RECIPE["gradient_clipping"]
    optimizer.step()
    dist.all_reduce(sums);dist.all_reduce(metrics)
    letter = float((sums[:3]*sums.new_tensor(LETTER_WEIGHTS)).sum()/samples)
    text = float(sums[3]/tokens)
    audit['loss_terms'] = dict(letter_loss=letter,text_loss=text,letter_CE_by_exit=(sums[:3]/samples).tolist(),
        actual_global_samples=samples,actual_remaining_answer_tokens=tokens,
        raw_option_norm_by_exit=(metrics[:,0]/samples).tolist(),
        raw_option_mean_by_exit=(metrics[:,1]/samples).tolist(),
        raw_label_mass_by_exit=(metrics[:,2]/samples).tolist(),
        raw_option_accuracy_by_exit=(metrics[:,3]/samples).tolist(),
        low_norm_fraction_by_exit=(metrics[:,4]/samples).tolist())
    return letter+TEXT_BETA*text,audit


def epoch_order(rows, epoch):
    return torch.randperm(rows, generator=torch.Generator().manual_seed(SEED + epoch)).tolist()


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
                    from eureka_audio.assets import check
                    if environment_identity() != contract["environment"]:
                        raise ValueError("environment changed after CPU admission")
                    actual = check(Path(config["model_dir"]),payload_hashes=True)
                    if {k:actual[k] for k in ('small_files','shards','hf_revision')} != contract["initialization"]:
                        raise ValueError("Eureka weights/config/tokenizer changed after admission")
        collective("GPU-node admission", verify_inputs)
        records = collective("index mmap", lambda: Records(config["index_dir"]))
        if len(records) != g["rows"]:
            raise ValueError("geometry/index row count mismatch")
        if stage_root is not None:
            stager = collective("start raw copy", lambda: Stager(records, stage_root, stage_token,
                                config["stage_workers"]) if rank == 0 else None)
        model, instance, model_audit = collective("complete BF16 Eureka initialization", lambda:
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
                if any(int(p.stem.rsplit("-", 1)[1]) > config["resume_step"] for p in path.parent.glob("model--step-*.ckpt")):
                    raise ValueError("newer checkpoint appeared after CPU admission")
                saved = torch.load(config["resume_checkpoint"], map_location="cpu", weights_only=True)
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
        tokenizer = instance.processor.tokenizer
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
                "dtype": "bfloat16_mixed", "autocast": True, "tf32": False, "grad_scaler": False})
            (run / "trainable_params.txt").write_text("\n".join(f"{n}\t{p.numel()}\t{list(p.shape)}"
                for n, p in model.named_parameters() if p.requires_grad) + "\n", encoding="utf-8")
        epoch, offset = cursor(step, g)
        consumed = 0
        for current_epoch in range(epoch, EPOCHS):
            order = epoch_order(g["rows"], current_epoch)
            seen = []
            start_update = offset if current_epoch == epoch else 0
            for update in range(start_update, g["steps_per_epoch"]):
                update_start = time.perf_counter()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats(device)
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
                decoder = model.eureka.backbone.model
                decoder.collect_diagnostics = step == start_step or (step+1) % 25 == 0
                loss, gradients = optimizer_update(ddp, batches, [bool(x) for x in indices], optimizer,
                                                   device, detailed=step == start_step)
                if step == start_step:
                    write_json(run / f"first_gradient_rank{rank}.json", gradients)
                step += 1
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step, g, group["lr_group"])
                actual = [i for ids in indices for i in ids]
                seen.extend(actual)
                consumed += len(actual)
                record = {"step": step, "epoch": current_epoch + 1, "epoch_update": update + 1,
                          "total_steps": g["total_steps"], "loss": loss, "lr_used": used_lr,
                          "lr_next": lr_at(step, g), "gradient_l2": gradients["l2"],
                          "lr_used_by_group": used_lrs, "lr_next_by_group": lrs_at(step, g),
                          "effective_global_batch": min(g["global_batch_size"], g["rows"]-update*g["global_batch_size"]),
                          "audio_read_mode": "local" if dataset.local else "shared"}
                record.update(gradients['loss_terms'])
                record['update_seconds'] = time.perf_counter()-update_start
                if device.type == 'cuda':
                    record['rank0_peak_allocated_gib'] = torch.cuda.max_memory_allocated(device)/1024**3
                    record['rank0_peak_reserved_gib'] = torch.cuda.max_memory_reserved(device)/1024**3
                if decoder.collect_diagnostics:
                    record["recurrence_diagnostics_rank0_last_micro"] = decoder.last_diagnostics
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
                            raise ValueError("frozen original model state changed")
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
            raise ValueError("wrong one-epoch horizon")
        def wait_copy():
            if rank == 0 and stager is not None:
                stager.thread.join()
                if stager.error or not stager.complete:
                    raise RuntimeError(f"raw copy did not complete: {stager.error}")
        collective("raw copy completion", wait_copy)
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
                write_json(run / "training_report.json", {"status": "PASS", "route": RECIPE["route"],
                    "geometry": g, "optimizer_steps": step, "checkpoint": str(path), "checkpoint_reload": "PASS",
                    "epochs": EPOCHS, "complete_epoch_coverage": True, "dataset_rows": g["rows"],
                    "total_training_rows": EPOCHS*g["rows"], "frozen_sha256": initial_frozen,
                    "precision": "bfloat16_mixed", "contract_sha256": digest(contract)})
        collective("final checkpoint reload", final)
        if rank == 0:
            print(json.dumps({"event": "TRAINING_PASS", "report": str(run / "training_report.json")}), flush=True)
        return {"status": "PASS", "step": step, "new_rank_rows": consumed}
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
        print(f"[eureka-ft] failure report could not be written: {path}: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stage-root")
    p.add_argument("--stage-token")
    args = p.parse_args()
    config = load_sealed(args.config)
    if config["contract"]["geometry"] != geometry(config["contract"]["geometry"]["rows"]):
        raise ValueError("production requires fixed 8-GPU/micro1/GA4/GBS32/one-epoch recipe")
    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE or not torch.cuda.is_available():
        raise RuntimeError("use the 8-GPU vc wrapper for production training")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if torch.cuda.device_count() != 8 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('expected eight visible BF16 GPUs in the compute allocation')
    if '3090' not in torch.cuda.get_device_name(local):
        raise RuntimeError('this fixed training entry requests 8x3090')
    if (config['audio_read_mode'] == 'stage') != bool(args.stage_root and args.stage_token):
        raise ValueError('staging mode/root/token differ')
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
