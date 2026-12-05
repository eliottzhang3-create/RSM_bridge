"""Recipe and immutable identities; importing this module needs only stdlib."""
from __future__ import annotations

import math
from pathlib import Path

from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1"
DEFAULT_DATA = BASE + "/data/Mizar/s2_samsone_paths_filtered_v2"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 2, 4, 3, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
MAX_LR, MIN_LR, WARMUP_RATIO = 1e-4, 5e-6, .05
CORE_START, CORE_END, PASSES = 13, 25, 3  # zero-based, exclusive end
SCHEDULE = tuple(range(CORE_START)) + tuple(range(CORE_START, CORE_END))*PASSES + tuple(range(CORE_END, 32))
LR_GROUPS = {"no_decay": {"max_lr": MAX_LR, "min_lr": MIN_LR, "weight_decay": 0.},
             "other": {"max_lr": MAX_LR, "min_lr": MIN_LR, "weight_decay": .01}}
MAX_TOKENS = 500
RECIPE = {
    "route": ROUTE, "training_data_format": FORMAT, "epochs": EPOCHS, "seed": SEED,
    "world_size": WORLD_SIZE, "microbatch": MICRO_BATCH, "accumulation": ACCUMULATION,
    "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False,
    "gradient_clipping": 1., "use_cache": False, "gradient_checkpointing": False,
    "trainable": ["WorkspaceEntry/mixers/norms/gates", "core LoRA A/B/pass/rem", "coda LoRA A/B"], "original_trainable_parameters": 0,
    "frozen_eval": ["all original Samsone modules"],
    "embedding_trainable": False, "tied_output_head_trainable": False,
    "sep_trainable": False, "physical_layers": 32, "projector_dropout": 0.,
    "adamw": {"max_lr": MAX_LR, "min_lr": MIN_LR, "betas": [.9, .999], "eps": 1e-8,
              "weight_decay": .01, "amsgrad": False, "maximize": False,
              "foreach": None, "capturable": False, "differentiable": False, "fused": None},
    "recurrence": {"layers_one_based": list(range(14, 26)), "passes": PASSES,
        "schedule_zero_based": list(SCHEDULE), "logical_layers": 56,
        "mode": "gated_workspace", "scope": "entire sequence, no modality branches",
        "entry_calls": [2,3], "entry_rank": 128,
        "entry": "A+tanh(gs)*(RMSMatch(Ns(prev),A)-A)+gm*B(A_linear(cat(Ns(prev),Na(A)))); no activation",
        "mixer": "12 independent rank128 modules before core blocks on passes2/3; x+delta_kappa*x+gamma*B(A_linear(Norm(prev_final_L25)))",
        "conditioning": "base+pass[p_idx]+remaining[rem_idx]; slots7; max_passes8; t_max3; indices(0,1),(1,0)",
        "core_lora": "six targets q/k/v/o/up/down; rank16 alpha32 dropout0; first OFF, passes2/3 ON; rank gates1+pass_delta+rem_delta",
        "coda_lora": "min(12,7)=7 layers; same six targets; rank16 alpha32; no pass scales; ON for T>1",
        "initialization": "Gaussian A std1/sqrt(in), entry/mixer B std1e-3, LoRA Bzero, gate/dkappa/offsetszero, normsone",
        "rms_match": "original per-token FP32 sqrt/ref divided by sqrt/src, eps1e-6; new norms eps1e-5",
        "whisper": "native final output only, no intermediate memory", "first_core_detached": True,
        "later_pass_detach": False, "final_norm_calls": 1,
        "supervision": "final pass only, coda once; no KL/MTP/DFlash/LoopCD",
        "shared_gradient": "natural autograd sum over two adapted uses; no pass-count division"},
    "lr_groups": LR_GROUPS,
    "warmup_ratio": WARMUP_RATIO, "warmup_rounding": "ceil",
    "lr": "first update=min; warmup last=max; cosine last actual update=min",
    "sequence": "native AudioLM: empty pretext, learned SEP, audio50, learned SEP, normalized prompt + ' answer: ', separately tokenized complete normalized answer + EOS",
    "max_sequence_tokens": MAX_TOKENS, "truncation": "forbidden",
    "loss": "native HF answer-only shifted CE/token mean per microbatch; actual microbatch mean then active-rank mean",
    "audio": "SoundFile FP32 -> each-channel16k -> native mono/first30/right-pad480000 -> Whisper features",
    "sampling": "each epoch exact whole manifest permutation; no replacement, padding or dropped tail",
    "audio_audit": "stat-only dataset; no pre-training full-audio decode pass",
}


def geometry(rows, world=WORLD_SIZE, micro=MICRO_BATCH, accumulation=ACCUMULATION):
    if any(type(x) is not int or x <= 0 for x in (rows, world, micro, accumulation)):
        raise ValueError("positive integer training geometry required")
    batch = world * micro * accumulation
    per_epoch = math.ceil(rows / batch)
    total = EPOCHS * per_epoch
    return {"rows": rows, "world_size": world, "microbatch": micro, "accumulation": accumulation,
            "global_batch_size": batch, "epochs": EPOCHS, "steps_per_epoch": per_epoch,
            "total_steps": total, "warmup_steps": min(math.ceil(total * WARMUP_RATIO), total - 1),
            "last_update_rows": rows % batch or batch,
            "checkpoint_steps": sorted({math.ceil(per_epoch * half / 2) for half in range(1, EPOCHS * 2 + 1)})}


def lr_at(completed, g, group="other"):
    """LR for the next actual optimizer update, independently per group."""
    index = min(completed, g["total_steps"] - 1)
    minimum, maximum = LR_GROUPS[group]["min_lr"], LR_GROUPS[group]["max_lr"]
    warm = g["warmup_steps"]
    if index < warm:
        if index == warm - 1:
            return maximum
        return minimum + (maximum - minimum) * index / (warm - 1)
    progress = (index - warm + 1) / (g["total_steps"] - warm)
    return minimum + (maximum - minimum) * .5 * (1 + math.cos(math.pi * progress))


def lrs_at(completed, g):
    return {name: lr_at(completed, g, name) for name in LR_GROUPS}


def cursor(step, g):
    if type(step) is not int or not 0 <= step <= g["total_steps"]:
        raise ValueError("invalid optimizer cursor")
    return divmod(step, g["steps_per_epoch"])


def code_identity():
    paths = [*PACKAGE.rglob("*.py"), PACKAGE / "native_template.json", PACKAGE / "native_sources.json",
             ROOT / "run_samsone356m_s2_l14_25x3_loopedqwen_3090.sh", PACKAGE / "run.sh"]
    paths += [ROOT / "samsone_stage1" / name for name in
              ("runtime.py", "common.py", "audio.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT / "samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT / "samsone_stage1/assets/whisper-tiny").glob("*.json"))
    paths += list((PACKAGE / "assets").rglob("*.json"))
    paths += [PACKAGE / "upstream_assets.json"]
    paths += [PACKAGE / "loopedqwen_sources.json", PACKAGE / "LICENSE.LoopQwen"]
    paths += list((ROOT / "samsone_s2_data_prepare").glob("*.py"))
    paths += list((ROOT / "mizar_s3_data_prepare").glob("*.py"))
    paths += [ROOT / "scripts/audit_mizar_s1_raw_audio.py"]
    # LF normalization makes the Windows -> GitHub -> Linux identity stable.
    return digest({p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n").hex())
                   for p in sorted(set(paths))})


def seal_json(path, value):
    value = dict(value)
    value["seal_sha256"] = digest(value)
    write_json(path, value)
    return value


def load_sealed(path):
    import json
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("seal_sha256") != digest({k: v for k, v in value.items() if k != "seal_sha256"}):
        raise ValueError(f"invalid seal: {path}")
    return value
