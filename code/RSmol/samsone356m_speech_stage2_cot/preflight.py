"""CPU-only manifest/index/model validation before a single vc submission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

from .contract import (DEFAULT_CHECKPOINT, DEFAULT_BASE_CHECKPOINT, DEFAULT_DATA, DEFAULT_AUDIO, DEFAULT_TEXT, RECIPE, code_identity,
                       EXPECTED_TASK_ROWS, PUBLISHED_CHECKPOINT_SHA256,
                       digest, geometry, identity, load_sealed, lr_at, lrs_at, seal_json, write_json)


def options():
    from samsone_stage1.common import WHISPER_CONFIG_DIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA))
    p.add_argument("--audio-dir", type=Path, default=Path(DEFAULT_AUDIO))
    p.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    p.add_argument("--base-checkpoint", type=Path, default=Path(DEFAULT_BASE_CHECKPOINT))
    p.add_argument("--text-model-dir", default=DEFAULT_TEXT)
    p.add_argument("--whisper-dir", default=str(WHISPER_CONFIG_DIR))
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--index-cache-root", type=Path, required=True)
    p.add_argument("--resume-checkpoint", type=Path)
    p.add_argument("--config-output", type=Path, required=True)
    p.add_argument("--stage-workers", type=int, default=4)
    p.add_argument("--loader-workers", type=int, default=4)
    return p


def environment_identity():
    import numpy, torch, torchaudio, transformers, soundfile
    return {"python": sys.version, **{m.__name__: str(m.__version__) for m in
            (numpy, torch, torchaudio, transformers, soundfile)}}


def build_optimizer(model, g):
    import torch
    from .model import optimizer_groups
    groups = optimizer_groups(model)
    for group in groups:
        group["lr"] = lr_at(0, g, group["name"])
    return torch.optim.AdamW(groups, lr=lr_at(0, g),
        betas=(.9, .95), eps=1e-8, weight_decay=.01, amsgrad=False, maximize=False,
        foreach=None, capturable=False, differentiable=False, fused=None)


def prepare(args):
    from samsone_stage1.common import offline
    from .checkpoint import validate
    from .data import build_index, verify_index
    from .model import build
    import torch
    offline()
    if args.stage_workers <= 0 or args.loader_workers <= 0:
        raise ValueError("worker counts must be positive")
    print("[speech-stage1] joining sealed lowercase tokens and final audio mapping; metadata/stat only", flush=True)
    index_dir = build_index(args.data_dir, args.audio_dir, args.text_model_dir, args.index_cache_root)
    index = verify_index(index_dir)
    if index["source_counts"] != EXPECTED_TASK_ROWS or index["rows"] != sum(EXPECTED_TASK_ROWS.values()):
        raise ValueError("production Stage2 requires EmotionCOT17840/HumanSpeech_en27006/LIME120549")
    print("[speech-stage2] strict Stage1 step3125 model transfer on CPU; new optimizer/schedule", flush=True)
    model, instance, audit = build(args, torch.device("cpu"))
    init = identity(args.checkpoint)
    if init["sha256"] != audit["checkpoint_sha256"] or identity(args.base_checkpoint)["sha256"] != PUBLISHED_CHECKPOINT_SHA256:
        raise ValueError("Stage1 source or base release changed during initialization")
    # Text model files are used for architecture/tokenizer only; no base model
    # weights are downloaded or used to overwrite the released Samsone model.
    assets = {str(p.resolve()): identity(p) for p in
              [Path(args.text_model_dir) / "config.json", Path(args.whisper_dir) / "config.json",
               Path(args.whisper_dir) / "preprocessor_config.json"]}
    contract = {"recipe": RECIPE, "code": code_identity(), "geometry": geometry(index["rows"]),
                "index_seal": index["seal_sha256"], "dataset_seal": index["binding"]["text_view_manifest"],
                "audio_seal": index["binding"]["audio_manifest"],
                "initialization": init, "base_initialization": identity(args.base_checkpoint),
                "source_stage1": audit["stage1_transfer"], "assets": assets, "environment": environment_identity()}
    output = args.output_root.resolve()
    step = 0
    if args.resume_checkpoint:
        resume = args.resume_checkpoint.resolve()
        if resume.parent.parent.parent != output:
            raise ValueError("resume must use the original outer output root")
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        step = validate(saved, model, build_optimizer(model, contract["geometry"]), contract)
        if any(int(p.stem.rsplit("-", 1)[1]) > step for p in resume.parent.glob("model--step-*.ckpt")):
            raise ValueError("a newer complete checkpoint exists; resume from the newest")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("fresh training needs a new empty output root")
    config = {"status": "READY_FOR_GPU", "contract": contract, "index_dir": str(index_dir),
              "data_dir": str(args.data_dir.resolve()), "output_root": str(output),
              "audio_dir": str(args.audio_dir.resolve()),
              "checkpoint": str(args.checkpoint.resolve()), "text_model_dir": str(Path(args.text_model_dir).resolve()),
              "base_checkpoint": str(args.base_checkpoint.resolve()),
              "whisper_dir": str(Path(args.whisper_dir).resolve()),
              "resume_checkpoint": str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
              "resume_identity": identity(args.resume_checkpoint) if args.resume_checkpoint else None,
              "resume_step": step, "stage_workers": args.stage_workers, "loader_workers": args.loader_workers,
              "model_audit": audit, "trainability": model.audit()}
    seal_json(args.config_output, config)
    print(json.dumps({"status": "READY_FOR_GPU", "geometry": contract["geometry"], "config": str(args.config_output),
                      "resume_step": step, "dtype": "float32", "audio_decode_audit": "NOT_RUN",
                      "initial_lrs": lrs_at(0, contract["geometry"]), "trainability": model.audit()}), flush=True)
    return config


def main():
    args = options().parse_args()
    try:
        prepare(args)
    except Exception:
        write_json(args.config_output.with_suffix(".failed.json"), {"status": "FAILED", "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
