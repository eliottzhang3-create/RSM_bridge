"""CPU-only manifest/index/model validation before a single vc submission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import traceback

from .contract import (DEFAULT_CHECKPOINT, DEFAULT_INITIAL, DEFAULT_DATA, DEFAULT_TEXT, RECIPE, code_identity,
                       digest, geometry, identity, load_sealed, lr_at, seal_json, write_json, EXPECTED_ROWS, EXPECTED_VIEWS)


def options():
    from samsone_stage1.common import WHISPER_CONFIG_DIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(DEFAULT_DATA))
    p.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    p.add_argument("--initial-checkpoint", type=Path, default=Path(DEFAULT_INITIAL))
    p.add_argument("--text-model-dir", default=DEFAULT_TEXT)
    p.add_argument("--whisper-dir", default=str(WHISPER_CONFIG_DIR))
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--index-cache-root", type=Path, required=True)
    p.add_argument("--resume-checkpoint", type=Path)
    p.add_argument("--config-output", type=Path, required=True)
    p.add_argument("--initialization-cache-root", type=Path, required=True)
    p.add_argument("--job-memory-gib", type=int, default=256)
    p.add_argument("--stage-workers", type=int, default=4)
    p.add_argument("--loader-workers", type=int, default=4)
    return p


def environment_identity():
    import numpy, torch, torchaudio, transformers, soundfile
    return {"python": sys.version, **{m.__name__: str(m.__version__) for m in
            (numpy, torch, torchaudio, transformers, soundfile)}}


from .optimization import build_optimizer


def prepare(args):
    from samsone_stage1.common import offline
    from .checkpoint import validate
    from .data import build_index, verify_index
    from .model import build
    import torch
    offline()
    if args.stage_workers <= 0 or args.loader_workers <= 0 or args.job_memory_gib <= 0:
        raise ValueError("worker counts and job memory must be positive")
    print("[samsone-spri] reading sealed full-answer v4 and indexing native text; no audio stat/decode", flush=True)
    index_dir = build_index(args.data_dir, args.text_model_dir, args.index_cache_root)
    index = verify_index(index_dir)
    report = json.loads((Path(args.data_dir)/"dataset_report.json").read_text(encoding="utf-8"))
    if (index["rows"] != EXPECTED_ROWS or report["retained_view_counts"] != EXPECTED_VIEWS
            or index["view_counts"] != EXPECTED_VIEWS):
        raise ValueError("production baseline requires1477384 rows and exact confirmed six v4 view counts")
    budget = index["staging"]
    required_gib = (budget["known_audio_bytes"]+32*1024**3+1024**3-1)//1024**3
    if args.job_memory_gib < required_gib:
        raise ValueError(f"known raw staging+32GiB reserve needs at least{required_gib}GiB; increase --memory-gib (current{args.job_memory_gib})")
    if budget["unknown_size_files"]:
        print(json.dumps({"event": "STAGING_SIZE_METADATA_PENDING", **budget,
                          "resolve_during": "node staging file stat, no audio duration/decode audit"}), flush=True)
    print("[samsone-spri] restoring Stage1 final and building/reusing sealed nonloop initialization on CPU; no SVD", flush=True)
    from .initialization import ensure_artifact
    initialized, artifact_dir = ensure_artifact(args, args.initialization_cache_root)
    args.moe_initialization = str(artifact_dir)
    print("[samsone-spri] strict complete FP32 MoE artifact load", flush=True)
    model, instance, audit = build(args, torch.device("cpu"))
    if model.context_limit != index["binding"]["context_limit"]:
        raise ValueError("token index and native LM context differ")
    init = identity(args.checkpoint)
    if init["sha256"] != audit["checkpoint_sha256"]:
        raise ValueError("initialization checkpoint changed while loading")
    # Text model files are used for architecture/tokenizer only; no base model
    # weights are downloaded or used to overwrite the released Samsone model.
    assets = {str(p.resolve()): identity(p) for p in
              [Path(args.text_model_dir) / "config.json", Path(args.whisper_dir) / "config.json",
               Path(args.whisper_dir) / "preprocessor_config.json"]}
    contract = {"recipe": RECIPE, "code": code_identity(), "geometry": geometry(index["rows"]),
                "index_seal": index["seal_sha256"], "dataset_seal": index["binding"]["dataset_seal"],
                "initialization": init, "released_initialization": identity(args.initial_checkpoint), "moe_initialization_seal": initialized["seal_sha256"],
                "assets": assets, "context_limit": model.context_limit, "environment": environment_identity()}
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
              "checkpoint": str(args.checkpoint.resolve()), "initial_checkpoint": str(args.initial_checkpoint.resolve()), "moe_initialization": str(artifact_dir), "text_model_dir": str(Path(args.text_model_dir).resolve()),
              "whisper_dir": str(Path(args.whisper_dir).resolve()),
              "resume_checkpoint": str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
              "resume_step": step, "stage_workers": args.stage_workers, "loader_workers": args.loader_workers,
              "job_memory_gib": args.job_memory_gib, "staging_audio_bytes": budget["total_audio_bytes"],
              "staging_known_audio_bytes": budget["known_audio_bytes"], "staging_unknown_size_files": budget["unknown_size_files"],
              "model_audit": audit, "trainability": model.audit()}
    seal_json(args.config_output, config)
    print(json.dumps({"status": "READY_FOR_GPU", "geometry": contract["geometry"], "config": str(args.config_output),
                      "resume_step": step, "dtype": "float32", "audio_decode_audit": "NOT_RUN"}), flush=True)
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
