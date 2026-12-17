"""Strict Stage1 final restoration; sealed loop initialization; no SVD or optimizer restoration."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch

from .contract import PACKAGE, RECIPE, code_identity, digest, identity, load_sealed, seal_json


def _native(args):
    from samsone_spri_stage1_eval import runtime, registry
    values = dict(vars(args), model=registry.KEY, step=11543)
    # JSON admission paths are strings on GPU nodes; the existing restorer
    # deliberately requires Path objects for checkpoint stat/identity checks.
    values.update(checkpoint=Path(args.checkpoint), initial_checkpoint=Path(args.initial_checkpoint))
    value = SimpleNamespace(**values)
    instance, audit = runtime.construct(value, device="cpu", dtype="float32")
    # Copy the already trained tensors into this isolated implementation; no SVD.
    for layer in instance.model.text_model.model.model.layers[5:25]:
        old = layer.mlp
        from .moe import SPRIMoE
        new = SPRIMoE(old.shared_experts, 0, initialize=False)
        new.load_state_dict(old.state_dict(), strict=True)
        layer.mlp = new
    return instance, audit


def ensure_artifact(args, cache_root):
    """Invoked once in CPU preflight. Reuse is bound to source/model/config/code."""
    from .model import TrainingModel
    init = identity(args.checkpoint)
    binding = {"stage1_checkpoint": init, "recipe": RECIPE, "code": code_identity(),
               "released_checkpoint": identity(args.initial_checkpoint),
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
            raise ValueError("Stage1 initialization changed while converting")
        lm = instance.model.text_model.model
        probe = torch.randn(1,4,lm.config.hidden_size,generator=torch.Generator().manual_seed(1234))
        mask = torch.ones(1,4,dtype=torch.long)
        with torch.no_grad():
            for layer in lm.model.layers[5:25]:
                layer.mlp.valid_mask = mask.bool()
            baseline = lm(inputs_embeds=probe,attention_mask=mask,use_cache=False).logits.clone()
        from .recurrent import install
        decoder = install(instance.model)
        model = TrainingModel(instance.model)
        model.eval()
        with torch.no_grad():
            decoder.gate_override = 0.
            bypass = lm(inputs_embeds=probe,attention_mask=mask,use_cache=False).logits
            torch.testing.assert_close(baseline,bypass,rtol=0,atol=0)
            decoder.gate_override = None
            normal = lm(inputs_embeds=probe,attention_mask=mask,use_cache=False).logits
            if not bool(torch.isfinite(normal).all()):
                raise ValueError('nonfinite initialized loop logits')
        reports = {"logical_trace": list(decoder.last_trace), "svd_executed": False,
                   "gate_zero_identity_max_error":float((bypass-baseline).abs().max()),
                   "initial_small_gate_max_logit_change":float((normal-baseline).abs().max()),
                   "adapters_added":sum(p.numel() for p in decoder.loop_adapters.parameters())+decoder.loop_step_emb.numel()}
        decoder.clear_records(); model.train()
        path = stage/"model.pt"
        with path.open("wb") as handle:
            torch.save({"state_dict": model.state_dict()}, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if identity(args.checkpoint) != init:
            raise ValueError("Stage1 initialization changed during loop conversion")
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
    if audit["checkpoint_sha256"] != seal["binding"]["stage1_checkpoint"]["sha256"]:
        raise ValueError("initialization artifact has another trained Stage1 parent")
    from .recurrent import install
    install(instance.model)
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
    audit = dict(audit, loop_initialization_seal=seal["seal_sha256"], conversion=seal["conversion"])
    return model, instance, audit
