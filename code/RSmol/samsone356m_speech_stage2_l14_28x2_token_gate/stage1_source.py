"""Strict model-only transfer from the completed schema202 Stage1 checkpoint."""
from __future__ import annotations

from pathlib import Path
import torch

from samsone356m_speech_stage1_audio_last2.contract import (RECIPE as PARENT_RECIPE, ROUTE as PARENT_ROUTE,
    geometry as parent_geometry, lrs_at as parent_lrs)
from .contract import PUBLISHED_CHECKPOINT_SHA256, digest, identity
from .model import frozen_digest, optimizer_groups, trainable_name


def restore_stage1(model, path):
    """model starts at the release; source trainable values are all retained."""
    before = identity(Path(path))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if identity(Path(path)) != before:
        raise ValueError("Stage1 checkpoint changed during model-only load")
    contract = saved.get("contract", {})
    g = parent_geometry(400000)
    if (saved.get("schema_version") != 202 or saved.get("route") != PARENT_ROUTE
            or saved.get("total_step") != 3125 or saved.get("cursor") != [1, 0]
            or saved.get("epochs") != 1 or saved.get("precision") != "float32" or saved.get("autocast") is not False
            or saved.get("grad_scaler", "missing") is not None
            or contract.get("recipe") != PARENT_RECIPE or contract.get("geometry") != g
            or contract.get("initialization", {}).get("sha256") != PUBLISHED_CHECKPOINT_SHA256
            or saved.get("contract_sha256") != digest(contract)
            or saved.get("scheduler") != {"completed_updates": 3125, "next_lrs": parent_lrs(3125, g)}):
        raise ValueError("requires completed Stage1 audio_last2 schema202/step3125/recipe/initialization")
    current, state = model.state_dict(), saved.get("state_dict", {})
    if set(state) != set(current):
        raise ValueError("Stage1 model inventory differs")
    initial_frozen = frozen_digest(model)
    if saved.get("frozen_sha256") != initial_frozen:
        raise ValueError("Stage1 frozen checksum differs from release")
    for name, expected in current.items():
        value = state[name]
        if (not torch.is_tensor(value) or value.shape != expected.shape or value.dtype != expected.dtype
                or not bool(torch.isfinite(value).all())):
            raise ValueError(f"invalid Stage1 tensor: {name}")
        if not trainable_name(name) and not torch.equal(expected.detach().cpu(), value.cpu()):
            raise ValueError(f"Stage1 changed frozen initialization: {name}")
    aliases = ["audio_lm.text_model." + name for name in
               ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")]
    if not all(torch.equal(state[aliases[0]], state[key]) for key in aliases):
        raise ValueError("Stage1 tied embedding aliases conflict")
    names = {id(p): name for name, p in model.named_parameters()}
    inventory = [[{"name": names[id(p)], "shape": list(p.shape), "dtype": str(p.dtype)} for p in group["params"]]
                 for group in optimizer_groups(model, allow_missing_gate=True)]
    if saved.get("optimizer_inventory") != inventory:
        raise ValueError("Stage1 trainable parameter roles differ")
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), state[name].cpu()):
            raise ValueError(f"Stage1 value not inherited exactly: {name}")
    model.audit()
    if frozen_digest(model) != initial_frozen:
        raise ValueError("frozen state changed during transfer")
    return {"status": "STAGE1_MODEL_TRANSFER_PASS", "source_identity": before,
            "schema": 202, "source_route": PARENT_ROUTE, "step": 3125,
            "source_contract_sha256": saved["contract_sha256"], "source_code": contract.get("code"),
            "state_entries": len(state), "all_values_exact": True, "frozen_sha256": initial_frozen,
            "optimizer_loaded": False, "scheduler_loaded": False, "rng_loaded": False}
