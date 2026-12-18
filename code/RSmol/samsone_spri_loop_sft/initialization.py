"""Seal an exact model-only source restore; fresh SFT optimizer/scheduler/RNG."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
import torch
from .contract import RECIPE, code_identity, digest, identity, load_sealed, seal_json


def _native(args):
    from .source_restore import construct
    return construct(args)


def verify_artifact(root, binding=None):
    root = Path(root)
    seal = load_sealed(root/"initialization.json")
    actual = identity(root/"model.pt")
    if (seal.get("status") != "PASS" or binding is not None and seal["binding"] != binding
            or seal["binding"]["recipe"] != RECIPE or seal["binding"]["code"] != code_identity()
            or any(actual[k] != seal["model"][k] for k in ("bytes", "sha256"))):
        raise ValueError("SFT initialization artifact changed or belongs to the other model/source")
    return seal


def ensure_artifact(args, cache_root):
    from samsone_spri_stage1_data_prepare.io_utils import publish
    binding = {"stage1_checkpoint":identity(args.checkpoint), "released_checkpoint":identity(args.initial_checkpoint),
               "recipe":RECIPE, "code":code_identity(), "text_config":identity(Path(args.text_model_dir)/"config.json"),
               "whisper_config":identity(Path(args.whisper_dir)/"config.json")}
    root = Path(cache_root)/digest(binding)
    if root.exists():
        return verify_artifact(root, binding), root
    root.parent.mkdir(parents=True, exist_ok=True)
    lock = root.with_suffix(".lock")
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        stage = Path(tempfile.mkdtemp(prefix=root.name+".building-", dir=root.parent))
        model, instance, audit = _native(args)
        if audit["checkpoint_sha256"] != binding["stage1_checkpoint"]["sha256"]:
            raise ValueError("SFT source changed while restoring")
        path = stage/"model.pt"
        with path.open("wb") as handle:
            torch.save({"state_dict":model.state_dict()}, handle)
            handle.flush(); os.fsync(handle.fileno())
        if identity(args.checkpoint) != binding["stage1_checkpoint"] or code_identity() != binding["code"]:
            raise ValueError("source/code changed during sealing")
        seal_json(stage/"initialization.json", {"status":"PASS", "binding":binding,
            "model":identity(path), "conversion":audit["source_restore"], "dense_audit":audit,
            "trainability":model.audit()})
        verify_artifact(stage, binding)
        publish(stage, root)
        return verify_artifact(root, binding), root
    finally:
        lock.unlink()


def load_model(args, device):
    seal = verify_artifact(args.moe_initialization)
    if (identity(args.checkpoint) != seal["binding"]["stage1_checkpoint"]
            or identity(args.initial_checkpoint) != seal["binding"]["released_checkpoint"]):
        raise ValueError("SFT artifact is bound to another checkpoint/release")
    model, instance, audit = _native(args)
    saved = torch.load(Path(args.moe_initialization)/"model.pt", map_location="cpu", weights_only=True, mmap=True)
    current, state = model.state_dict(), saved["state_dict"]
    if set(current) != set(state) or any(not torch.equal(value, state[name]) for name,value in current.items()):
        raise ValueError("sealed SFT artifact is not exactly the restored source model")
    del saved, current, state
    model.to(device); model.audit()
    audit.update(sft_initialization_seal=seal["seal_sha256"], conversion=seal["conversion"])
    return model, instance, audit
