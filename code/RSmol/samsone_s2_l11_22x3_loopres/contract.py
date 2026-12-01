"""Recipe and immutable identities; importing this module needs only stdlib."""
from __future__ import annotations

import math
from pathlib import Path

from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_ac_avqa_training_data import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone134m_ac_full_avqa_l11_22x3_loopres_frozen_embed_fp32_2epochs_gbs128_v1"
DEFAULT_DATA = BASE + "/data/Mizar/ac_full_avqa_merged_v1"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_134m_model_bf16.ckpt"
DEFAULT_TEXT = BASE + "/models/SmolLM2"
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 2, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
MAX_LR, MIN_LR, WARMUP_RATIO = 3e-5, 3e-6, .05
LR_GROUPS = {"all": {"max_lr": MAX_LR, "min_lr": MIN_LR}}
SCHEDULE = tuple(range(10)) + tuple(range(10, 22)) * 3 + tuple(range(22, 30))
MAX_TOKENS = 500
RECIPE = {
    "route": ROUTE, "training_data_format": FORMAT, "epochs": EPOCHS, "seed": SEED,
    "world_size": WORLD_SIZE, "microbatch": MICRO_BATCH, "accumulation": ACCUMULATION,
    "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False,
    "gradient_clipping": None, "use_cache": False, "gradient_checkpointing": False,
    "trainable": ["projector.*", "text_model.* except shared embedding/head weight"], "frozen_eval": ["audio_encoder.*"],
    "embedding_trainable": False, "tied_output_head_trainable": False,
    "sep_trainable": False, "physical_layers": 30, "projector_dropout": .5,
    "recurrence": {"layers_one_based": list(range(11, 23)), "passes": 3,
        "schedule_zero_based": list(SCHEDULE), "logical_layers": 54,
        "architecture": "LoopRes", "blocks_one_based": [[11, 16], [17, 22]],
        "attn_res_blocks": 2, "previous_step": 1, "prelude_always_visible": True,
        "partial_sum": "attention and MLP updates; reset to None at every block",
        "sources": "prelude + previous-loop blocks + current completed blocks + partial update sum",
        "readout_sources": ["P", "B2.1", "B2.2", "B3.1", "B3.2"],
        "query_initialization": "zeros", "static_key_initialization": "N(0,1)",
        "read_norm_initialization": "ones; native rms_norm_eps", "read_backend": "pytorch_fp32",
        "read_calls": 73, "max_sources": 5, "gate": None,
        "scope": "all sequence positions", "detach": False, "final_norm_calls": 1},
    "adamw": {"max_lr": MAX_LR, "min_lr": MIN_LR, "betas": [.9, .999], "eps": 1e-8,
              "weight_decay": .01, "amsgrad": False, "maximize": False,
              "foreach": None, "capturable": False, "differentiable": False, "fused": None},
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
            "checkpoint_steps": sorted({math.ceil(total * q / 4) for q in range(1, 5)})}


def lr_at(completed, g, group="all"):
    """LR for the next real update (zero-based completed-update cursor)."""
    index = min(completed, g["total_steps"] - 1)
    minimum, maximum = LR_GROUPS[group]["min_lr"], LR_GROUPS[group]["max_lr"]
    warm = g["warmup_steps"]
    if index < warm:
        if index == warm - 1:
            return maximum
        return minimum + (maximum - minimum) * (index / (warm - 1) if warm > 1 else 1.)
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
             ROOT / "run_samsone_s2_l11_22x3_loopres_3090.sh", PACKAGE / "run.sh"]
    paths += [ROOT / "samsone_stage1" / name for name in
              ("runtime.py", "common.py", "audio.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT / "samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT / "samsone_stage1/assets/whisper-tiny").glob("*.json"))
    paths += [ROOT / "samsone_ac_avqa_training_data.py"]
    paths += list((ROOT / "samsone_ac_avqa_data_prepare").glob("*.py"))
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
