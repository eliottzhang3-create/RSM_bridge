"""Native-compatible full-state checkpoint and exact per-rank RNG recovery."""
from __future__ import annotations

import os
import math
from pathlib import Path
import random

import numpy as np
import torch

from .contract import ROUTE, SCHEMA, STAGE, cursor, digest, stage_lr_at, stage_lrs_at,moment_steps,TEXT_EPOCHS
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


def state_digest(state):
    import hashlib
    return digest({n:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=hashlib.sha256(v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()) for n,v in state.items()})

def model_digest(model):return state_digest(model.state_dict())


def progress(training_stage,step,g):
    if training_stage not in ('prepare','formal') or type(step) is not int:raise ValueError('invalid training stage')
    limit=g['prepare_steps'] if training_stage=='prepare' else g['total_steps']
    if not 0<=step<=limit:raise ValueError('invalid stage-local cursor')
    return dict(training_stage=training_stage,stage_step=step,
        physical_updates=step if training_stage=='prepare' else g['prepare_steps']+step)


def payload(model, optimizer, contract, step, states, frozen,*,training_stage='formal'):
    g = contract["geometry"]
    return cpu_snapshot({"schema_version": SCHEMA, "route": ROUTE, "contract": contract, "contract_sha256": digest(contract),
            "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
            "progress":progress(training_stage,step,g),"preparation_receipt":getattr(model,'preparation_receipt',None),
            "optimizer_inventory": inventory(model, optimizer), "total_step": step,
            "cursor": [0,step] if training_stage=='prepare' else list(cursor(step, g)), "scheduler": {"completed_updates": step, "next_lrs": stage_lrs_at(step, g,training_stage)},
            "random_state_by_rank": states, "frozen_sha256": frozen, "epochs": 2, "text_epochs":list(TEXT_EPOCHS),
            "precision": "float32", "autocast": False, "grad_scaler": None,
            "stage": STAGE})


def validate(saved, model, optimizer, contract, *, allow_complete=False):
    g = contract["geometry"]
    step = saved.get("total_step")
    stage=saved.get('progress',{}).get('training_stage')
    expected=progress(stage,step,g)
    receipt=saved.get('preparation_receipt')
    if stage=='prepare':
        if receipt is not None:raise ValueError('preparation cannot carry a formal receipt')
    elif (not isinstance(receipt,dict) or set(receipt)!={'steps','checkpoint','checkpoint_identity','model_sha256','reset_seed','optimizer_reset','rng_reset','data_cursor_reset'}
            or receipt['steps']!=g['prepare_steps'] or receipt['reset_seed']!=contract['recipe']['seed']
            or any(receipt[k] is not True for k in ('optimizer_reset','rng_reset','data_cursor_reset'))
            or not isinstance(receipt['model_sha256'],str) or len(receipt['model_sha256'])!=64):raise ValueError('incomplete preparation/reset receipt')
    if stage=='formal' and step==0:
        # During resume admission the live model is still published; compare saved
        # state below independently instead of requiring it to match live values.
        actual=state_digest(saved['state_dict'])
        if actual!=receipt['model_sha256']:raise ValueError('reset model changed at formal step0')
    if (saved.get("schema_version") != SCHEMA or saved.get("route") != ROUTE or saved.get("contract") != contract
            or saved.get("contract_sha256") != digest(contract)
            or saved.get('progress')!=expected or (stage=='prepare' and step<1)
            or (stage=='formal' and step == g["total_steps"] and not allow_complete)
            or saved.get("cursor") != ([0,step] if stage=='prepare' else list(cursor(step, g))) or saved.get("epochs") != 2
            or saved.get("text_epochs")!=list(TEXT_EPOCHS)
            or saved.get("precision") != "float32" or saved.get("autocast") is not False
            or saved.get("grad_scaler", "missing") is not None
            or saved.get("scheduler") != {"completed_updates": step, "next_lrs": stage_lrs_at(step, g,stage)}):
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
        if group["lr"] != stage_lr_at(step, g, group["role"],stage):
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


def assert_latest(path):
    path=Path(path).resolve();outer=path.parent.parent.parent
    candidates=[(0 if stage=='prepare' else 1,int(p.stem.rsplit('-',1)[1]),p.resolve())
        for stage,folder in (('prepare','preparation'),('formal','formal'))
        for p in (outer/folder/'checkpoints').glob('model--step-*.ckpt')]
    if not candidates or max(candidates,key=lambda x:x[:2])[2]!=path:raise ValueError('resume must use newest complete checkpoint across both stages')


def verify_receipt(saved,outer,model,optimizer,contract):
    if saved['progress']['training_stage']=='prepare':return
    from .contract import identity
    receipt=saved['preparation_receipt'];path=Path(receipt['checkpoint']).resolve()
    expected=Path(outer).resolve()/'preparation/checkpoints'/f"model--step-{contract['geometry']['prepare_steps']}.ckpt"
    if path!=expected or identity(path)!=receipt['checkpoint_identity']:raise ValueError('preparation checkpoint identity differs')
    prepared=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    validate(prepared,model,optimizer,contract,allow_complete=True)
    if prepared['progress']['training_stage']!='prepare' or prepared['total_step']!=receipt['steps']:raise ValueError('wrong preparation provenance')
    value=state_digest(prepared['state_dict'])
    if value!=receipt['model_sha256'] or identity(path)!=receipt['checkpoint_identity']:raise ValueError('preparation model digest changed')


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
    protected = set(g['prepare_checkpoint_steps'] if value['progress']['training_stage']=='prepare' else [0,*g['checkpoint_steps']])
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
