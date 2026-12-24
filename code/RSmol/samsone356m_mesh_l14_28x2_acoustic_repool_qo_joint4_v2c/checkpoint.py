"""Native-compatible full-state checkpoint and exact per-rank RNG recovery."""
from __future__ import annotations

import os
import math
from pathlib import Path
import random

import numpy as np
import torch

from .contract import ROUTE, SCHEMA, STAGE, cursor, digest, lr_at, lrs_at,moment_steps,TEXT_EPOCHS,EPOCHS,phase_state
from .model import frozen_digest, trainable_name, parameter_role


def rng_state(device):
    state = np.random.get_state()
    # Avoid NumPy objects so the full payload is also weights_only-loadable by
    # the existing Samsone inference checkpoint loader.
    return {"python": random.getstate(), "numpy": [state[0], torch.tensor(state[1].astype("int64")),
            int(state[2]), int(state[3]), float(state[4])], "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    value = state["numpy"]
    np.random.set_state((value[0], value[1].cpu().numpy().astype("uint32"), *value[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def inventory(model, optimizer):
    names = {id(p): name for name, p in model.named_parameters()}
    return [[{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)} for p in group["params"]]
            for group in optimizer.param_groups]


def cpu_snapshot(value):
    """Detached owning snapshot: validation/save never mix live CUDA and CPU."""
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_snapshot(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(v) for v in value)
    return value


def payload(model, optimizer, contract, step, states, frozen):
    g = contract["geometry"]
    return cpu_snapshot({"schema_version": SCHEMA, "route": ROUTE, "contract": contract, "contract_sha256": digest(contract),
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "optimizer_inventory": inventory(model, optimizer), "total_step": step,
            "cursor": list(cursor(step, g)), "training_phase":phase_state(step,g),
            "scheduler": {**phase_state(step,g), "next_lrs": lrs_at(step, g)},
            "random_state_by_rank": states, "frozen_sha256": frozen, "epochs": EPOCHS, "text_epochs":list(TEXT_EPOCHS),
            "precision": "float32", "autocast": False, "grad_scaler": None,
            "stage": STAGE})


def validate(saved, model, optimizer, contract, *, allow_complete=False):
    g = contract["geometry"]
    step = saved.get("total_step")
    if (saved.get("schema_version") != SCHEMA or saved.get("route") != ROUTE or saved.get("contract") != contract
            or saved.get("contract_sha256") != digest(contract)
            or type(step) is not int or not 1 <= step <= g["total_steps"]
            or (step == g["total_steps"] and not allow_complete)
            or saved.get("cursor") != list(cursor(step, g)) or saved.get("epochs") != EPOCHS
            or saved.get("text_epochs")!=list(TEXT_EPOCHS)
            or saved.get("precision") != "float32" or saved.get("autocast") is not False
            or saved.get("grad_scaler", "missing") is not None
            or saved.get("training_phase") != phase_state(step,g)
            or saved.get("scheduler") != {**phase_state(step,g), "next_lrs": lrs_at(step, g)}):
        raise ValueError("checkpoint recipe/data/code/environment/cursor/FP32 identity mismatch")
    if saved.get("stage") != STAGE:
        raise ValueError("checkpoint direct-S2 stage differs")
    if saved.get("optimizer_inventory") != inventory(model, optimizer):
        raise ValueError("optimizer named inventory changed")
    current, state = model.state_dict(), saved.get("state_dict", {})
    if set(current) != set(state):
        raise ValueError("checkpoint model state inventory differs")
    for name, original in current.items():
        value = state[name]
        if (not torch.is_tensor(value) or value.shape != original.shape or value.dtype != original.dtype
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"invalid model tensor: {name}")
        if not trainable_name(name):
            if not torch.equal(original.detach().cpu(), value.cpu()):
                raise ValueError(f"frozen initialization changed: {name}")
    aliases = ["audio_lm.text_model." + name for name in
               ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")]
    if not all(torch.equal(state[aliases[0]].cpu(), state[key].cpu()) for key in aliases):
        raise ValueError("checkpoint tied embedding aliases disagree")
    if frozen_digest(model) != saved.get("frozen_sha256"):
        raise ValueError("frozen checkpoint identity differs")
    opt = saved.get("optimizer", {})
    groups = opt.get("param_groups", [])
    fresh = optimizer.state_dict()["param_groups"]
    if len(groups) != len(fresh):
        raise ValueError("optimizer group count changed")
    ids = []
    for group, expected, live in zip(groups, fresh, optimizer.param_groups):
        if set(group) != set(expected) or group["params"] != expected["params"]:
            raise ValueError("optimizer ID order/inventory changed")
        for key in expected.keys() - {"params", "lr"}:
            if group[key] != expected[key]:
                raise ValueError(f"optimizer option changed: {key}")
        if group["lr"] != lr_at(step, g, group["role"]):
            raise ValueError("optimizer next LR differs from cursor")
        for key, param in zip(group["params"], live["params"]):
            ids.append(key)
            moments = opt.get("state", {}).get(key, {})
            expected_steps = moment_steps(step,g,group['role'])
            if not expected_steps:
                if moments or key in opt.get("state", {}):
                    raise ValueError("unexpected Adam state for inactive parameter")
                continue
            if set(moments) != {"step", "exp_avg", "exp_avg_sq"} or float(moments["step"]) != expected_steps:
                raise ValueError("optimizer moments/group step incomplete")
            for name in ("exp_avg", "exp_avg_sq"):
                value = moments[name]
                if value.shape != param.shape or value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
                    raise ValueError("invalid FP32 optimizer moment")
    expected_ids = {key for group in groups if moment_steps(step,g,group['role']) for key in group["params"]}
    if len(ids) != len(set(ids)) or expected_ids != set(opt.get("state", {})):
        raise ValueError("duplicated/extra/missing optimizer state")
    states = saved.get("random_state_by_rank")
    if not isinstance(states, list) or len(states) != g["world_size"]:
        raise ValueError("every rank RNG is required")
    for item in states:
        if (not isinstance(item, dict) or set(item) != {"python", "numpy", "torch", "cuda"}
                or not torch.is_tensor(item["torch"]) or item["torch"].dtype != torch.uint8
                or (next(model.parameters()).device.type == "cuda" and
                    (not torch.is_tensor(item["cuda"]) or item["cuda"].dtype != torch.uint8))):
            raise ValueError("incomplete rank RNG state")
        value = item["numpy"]
        if (not isinstance(value, list) or len(value) != 5 or value[0] != "MT19937"
                or not torch.is_tensor(value[1]) or value[1].shape != (624,) or value[1].dtype != torch.int64
                or type(value[2]) is not int or not 0 <= value[2] <= 624 or value[3] not in (0, 1)
                or not isinstance(value[4], float) or not math.isfinite(value[4])
                or item["torch"].shape != torch.get_rng_state().shape):
            raise ValueError("invalid NumPy/CPU RNG state")
        random.Random().setstate(item["python"])
    return step


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    complete = sorted(path.parent.glob("model--step-*.ckpt"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    g = value["contract"]["geometry"]
    protected = set(g["protected_checkpoint_steps"])
    ordinary = [p for p in complete if int(p.stem.rsplit("-", 1)[1]) not in protected]
    for old in ordinary[:-2]:
        old.unlink()


def recover_metrics(path, step):
    """Keep a backup, then retain exactly the durable checkpoint's prefix."""
    path = Path(path)
    if not path.exists():
        if step:
            raise ValueError("checkpoint is ahead of missing metrics journal")
        return
    raw = path.read_bytes()
    import json
    lines = raw.splitlines(keepends=True)
    kept, previous = [], 0
    for index, line in enumerate(lines):
        try:
            value = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index != len(lines)-1 or line.endswith(b"\n"):
                raise ValueError("corrupt complete metrics journal row")
            break
        if value["step"] != previous + 1:
            raise ValueError("noncontiguous metrics journal")
        previous = value["step"]
        if value["step"] <= step:
            kept.append(line if line.endswith(b"\n") else line + b"\n")
    if previous < step:
        raise ValueError("checkpoint is ahead of durable metrics")
    if b"".join(kept) != raw:
        import time
        path.with_name(path.name + f".before-resume-{time.time_ns()}.bak").write_bytes(raw)
        path.write_bytes(b"".join(kept))
