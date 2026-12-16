"""One CPU SVD conversion, sealed complete initialization, no per-rank SVD."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from .contract import PACKAGE, RECIPE, code_identity, digest, identity, load_sealed, seal_json
from .moe import replace_ffns


def _native(args):
    from samsone_stage1.runtime import construct
    return construct(args, device="cpu", dtype="float32")


def ensure_artifact(args, cache_root):
    """Invoked once in CPU preflight. Reuse is bound to source/model/config/code."""
    from .model import TrainingModel
    init = identity(args.checkpoint)
    binding = {"dense_checkpoint": init, "recipe": RECIPE, "code": code_identity(),
               "text_config": identity(Path(args.text_model_dir)/"config.json"),
               "whisper_config": identity(Path(args.whisper_dir)/"config.json")}
    root = Path(cache_root)/digest(binding)
    if root.exists():
        return verify_artifact(root, binding), root
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_suffix(".lock")
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        from samsone_spri_stage1_data_prepare.io_utils import publish
        stage = Path(tempfile.mkdtemp(prefix=root.name+".building-", dir=root.parent))
        instance, audit = _native(args)
        if audit["checkpoint_sha256"] != init["sha256"]:
            raise ValueError("released initialization changed while converting")
        reports = replace_ffns(instance.model)
        model = TrainingModel(instance.model)
        path = stage/"model.pt"
        with path.open("wb") as handle:
            torch.save({"state_dict": model.state_dict()}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if identity(args.checkpoint) != init:
            raise ValueError("released initialization changed during SVD")
        seal_json(stage/"initialization.json", {"status": "PASS", "binding": binding,
                  "model": identity(path), "conversion": reports, "dense_audit": audit,
                  "trainability": model.audit()})
        verify_artifact(stage, binding)
        publish(stage, root)
        return verify_artifact(root, binding), root
    finally:
        lock.unlink()


def verify_artifact(root, binding=None):
    root = Path(root)
    seal = load_sealed(root/"initialization.json")
    actual = identity(root/"model.pt")
    if (seal.get("status") != "PASS" or (binding is not None and seal["binding"] != binding)
            or any(actual[k] != seal["model"][k] for k in ("bytes", "sha256"))):
        raise ValueError("SPRI initialization artifact changed or belongs to another source")
    return seal


def load_model(args, device):
    from .model import TrainingModel
    seal = verify_artifact(args.moe_initialization)
    instance, audit = _native(args)
    if audit["checkpoint_sha256"] != seal["binding"]["dense_checkpoint"]["sha256"]:
        raise ValueError("initialization artifact has another released dense parent")
    replace_ffns(instance.model, initialize=False)
    model = TrainingModel(instance.model)
    value = torch.load(Path(args.moe_initialization)/"model.pt", map_location="cpu", weights_only=True)
    state = value["state_dict"]
    current = model.state_dict()
    if set(state) != set(current):
        raise ValueError("SPRI artifact state inventory differs")
    for name, p in current.items():
        x = state[name]
        if x.shape != p.shape or x.dtype != p.dtype or not bool(torch.isfinite(x).all()):
            raise ValueError("invalid initialized SPRI tensor: "+name)
    model.load_state_dict(state, strict=True)
    del value, state, current
    model.to(device)
    model.audit()
    audit = dict(audit, spri_initialization_seal=seal["seal_sha256"], conversion=seal["conversion"])
    return model, instance, audit
