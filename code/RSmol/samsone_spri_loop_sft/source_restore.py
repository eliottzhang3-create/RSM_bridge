"""Model-only final LOOP restoration; never restore optimizer/RNG or rerun SVD."""
from __future__ import annotations

import copy
import importlib
from pathlib import Path
import torch

from .contract import SOURCE_PACKAGE, SOURCE_SCHEMA, SOURCE_STAGE, SOURCE_STEP, digest, identity
from .model import TrainingModel, frozen_digest, parameter_role, trainable_name
from .moe import replace_ffns


def source_contract(saved):
    source = importlib.import_module(SOURCE_PACKAGE + ".contract")
    if not isinstance(saved, dict):
        raise ValueError("source must be a complete checkpoint dictionary")
    c = saved.get("contract", {})
    geometry = source.geometry(source.EXPECTED_ROWS)
    if (saved.get("schema_version") != SOURCE_SCHEMA or saved.get("stage") != SOURCE_STAGE
            or saved.get("route") != source.ROUTE or saved.get("total_step") != SOURCE_STEP
            or type(saved.get("total_step")) is not int or saved.get("cursor") != [2, 0]
            or saved.get("epochs") != 2 or saved.get("precision") != "float32"
            or saved.get("autocast") is not False or saved.get("grad_scaler", "missing") is not None
            or not isinstance(c, dict) or c.get("recipe") != source.RECIPE or c.get("geometry") != geometry
            or c.get("execution", {}).get("kind", "formal") != "formal"
            or saved.get("contract_sha256") != digest(c)
            or saved.get("scheduler") != {"completed_updates": SOURCE_STEP,
                                          "next_lrs": source.lrs_at(SOURCE_STEP, geometry)}
            or type(c.get("context_limit")) is not int or c["context_limit"] <= 52):
        raise ValueError(f"requires {SOURCE_STAGE} schema{SOURCE_SCHEMA} final23086/cursor[2,0] source; wrong model or stage")
    # Historical source code/data identities remain provenance. The sealed S2
    # data and current SFT code are checked independently; no old S1 files needed.
    return c


def restore_state(model, saved):
    source = importlib.import_module(SOURCE_PACKAGE + ".contract")
    state, current = saved.get("state_dict"), model.state_dict()
    if not isinstance(state, dict) or set(state) != set(current):
        raise ValueError("source complete model state inventory differs")
    for name, value in state.items():
        original = current[name]
        if (not torch.is_tensor(value) or value.shape != original.shape or value.dtype != original.dtype
                or value.is_floating_point() and value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            raise ValueError("invalid source FP32 model tensor: " + name)
        if not trainable_name(name) and not torch.equal(value, original):
            raise ValueError("frozen released value differs: " + name)
    if frozen_digest(model) != saved.get("frozen_sha256"):
        raise ValueError("source frozen checksum differs from original release")
    groups = {role: [] for role in source.PEAKS}
    for name, p in model.named_parameters():
        if trainable_name(name):
            groups[parameter_role(name, p)].append({"name":name, "shape":list(p.shape), "dtype":str(p.dtype)})
    if saved.get("optimizer_inventory") != list(groups.values()):
        raise ValueError("source named training inventory differs")
    aliases = ["audio_lm.text_model." + name for name in
               ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")]
    if not all(torch.equal(state[aliases[0]], state[name]) for name in aliases):
        raise ValueError("source tied embedding aliases disagree")
    model.load_state_dict(state, strict=True)
    if any(not torch.equal(v, state[name]) for name,v in model.state_dict().items()):
        raise ValueError("model-only source restore changed tensor values")
    model.audit()
    return {"strict_load":True, "loaded_values_exact":True, "state_entries":len(state),
            "source_schema":SOURCE_SCHEMA, "source_stage":SOURCE_STAGE, "source_step":SOURCE_STEP,
            "optimizer_restored":False, "rng_restored":False, "svd_executed":False,
            "learned_adapters_restored":SOURCE_STAGE == "LOOP", "added_parameters":0}


def construct(args):
    from samsone_stage1 import runtime as native
    before = identity(args.checkpoint)
    released_before = identity(args.initial_checkpoint)
    base = copy.copy(args)
    base.checkpoint = Path(args.initial_checkpoint)
    instance, audit = native.construct(base, device="cpu", dtype="float32")
    saved = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=True, mmap=True)
    c = source_contract(saved)
    if (c.get("released_initialization", {}).get("sha256") != audit["checkpoint_sha256"]
            or audit["checkpoint_sha256"] != released_before["sha256"]
            or c["context_limit"] != instance.model.text_model.model.config.max_position_embeddings):
        raise ValueError("source original release or LM context differs")
    replace_ffns(instance.model, initialize=False)
    from .recurrent import install
    install(instance.model)  # Temporary shapes are completely overwritten below.
    model = TrainingModel(instance.model)
    restored = restore_state(model, saved)
    del saved
    if identity(args.checkpoint) != before or identity(args.initial_checkpoint) != released_before:
        raise ValueError("source/released checkpoint changed during restoration")
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=before["sha256"],
                 initial_checkpoint_sha256=released_before["sha256"], source_restore=restored,
                 source_contract_sha256=digest(c), implementation="isolated_S2_model_only_restore")
    return model, instance, audit
