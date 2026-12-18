"""Real two-update GPU memory/gradient checks, followed by exact state/RNG restore."""
from __future__ import annotations

import gc
import torch
import torch.distributed as dist

from .checkpoint import rng_state, restore_rng
from .data import collate
from .model import parameter_role
from .optimization import build_optimizer, optimizer_update, set_lrs


def node_smoke(ddp, dataset, tokenizer, g, device, collective):
    model = ddp.module
    initial = {n: x.detach().cpu().clone() for n, x in model.state_dict().items()}
    rng = rng_state(device)
    optimizer = build_optimizer(model, g)
    results = {}
    try:
        def load():
            item = dataset[dataset.records.seal["longest_row"]]
            return collate([item]*g["microbatch"], tokenizer)
        batch = collective("GPU longest-row smoke input", load)
        batches, active = [batch]*g["accumulation"], [True]*g["accumulation"]
        for phase, completed in (("first", 0), ("allocated_moments", 1)):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            set_lrs(optimizer, completed, g)
            metrics, gradients = optimizer_update(ddp, batches, active, optimizer, device, g, completed,
                collective, diagnose=True, detailed=True)
            peak = torch.tensor(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                                device=device, dtype=torch.int64)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            results[phase] = {"loss": metrics["loss"], "gradient_l2": gradients["l2"],
                              "gradient_after_clip_l2": gradients["after_clip_l2"],
                              "peak_allocated_bytes_all_rank_max": int(peak),
                              "gradient_ratio": gradients["gradient_ratio"]}
    finally:
        model.load_state_dict(initial, strict=True)
        optimizer.zero_grad(set_to_none=True)
        del optimizer, initial
        gc.collect()
        restore_rng(rng, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {"phases": results, "formal_updates_consumed": 0, "state_rng_restored": True,
            "probe": "longest retained sequence repeated at actual micro4/GA4 on all8 ranks"}
