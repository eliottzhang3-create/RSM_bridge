"""Recipe and immutable identities; importing this module needs only stdlib."""
from __future__ import annotations

import math
from pathlib import Path

from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
FORMAT = 'samsone_audiomcq_cot3_train_v1'

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_audiomcq_cot3_l14_25x4_lora8_gate_fp32_2epochs_gbs64_lambda0p01_v1"
DEFAULT_DATA = BASE + "/outputs/RSmol/audiomcq_cot3_full_4x4090_v1/run_001"
DEFAULT_AUDIO_REFERENCE = BASE + "/data/Mizar/ac_full_avqa_merged_v1"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 1, 8, 2, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
MAX_LR, MIN_LR, WARMUP_RATIO = 2e-5, 1e-6, .05
LR_GROUPS = {"loop": {"max_lr": 4e-5, "min_lr": 2e-6},
             "gate": {"max_lr": 8e-5, "min_lr": 4e-6},
             "other": {"max_lr": MAX_LR, "min_lr": MIN_LR}}
CORE_START, CORE_END, PHYSICAL_LAYERS, PASSES = 13, 25, 32, 4
SCHEDULE = tuple(range(CORE_START)) + tuple(range(CORE_START, CORE_END)) * PASSES + tuple(range(CORE_END, PHYSICAL_LAYERS))
MAX_TOKENS = 500
PROCESS_SUPERVISION_WEIGHT = 0.01
MAPPING_POLICY = 'sealed provenance then verified historical TSV exact success; drop unresolved rows with audit; no path guessing'
RECIPE = {
    "route": ROUTE, "training_data_format": FORMAT, "epochs": EPOCHS, "seed": SEED,
    "world_size": WORLD_SIZE, "microbatch": MICRO_BATCH, "accumulation": ACCUMULATION,
    "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False,
    "gradient_clipping": None, "use_cache": False, "gradient_checkpointing": False,
    "trainable": ["projector.*", "text_model.* except shared embedding/head weight"], "frozen_eval": ["audio_encoder.*"],
    "embedding_trainable": False, "tied_output_head_trainable": False,
    "sep_trainable": False, "physical_layers": PHYSICAL_LAYERS, "projector_dropout": .5,
    "recurrence": {"layers_one_based": list(range(14, 26)), "passes": 4,
        "schedule_zero_based": list(SCHEDULE), "logical_layers": 68,
        "gate": "sigmoid(Linear(cat(candidate, previous), dim=-1)); g*candidate+(1-g)*previous",
        "gate_shared": True, "gate_calls": 4, "gate_first_pass": True,
        "gate_weight_init": 0., "gate_bias_init": -2., "gate_output": "token_and_channel",
        "gate_scope": "all sequence positions", "detach": False, "final_norm_calls": 4},
    "lora": {"rank": 8, "alpha": 16, "dropout": 0., "loop_banks": 4,
             "step_tail_banks": 1, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
             "base_trainable": True, "lr_group": "gate", "step_tail_in_answer": False,
             "initialization": "A kaiming_uniform; B zero; independent banks"},
    "adamw": {"max_lr": MAX_LR, "min_lr": MIN_LR, "betas": [.9, .999], "eps": 1e-8,
              "weight_decay": .01, "amsgrad": False, "maximize": False,
              "foreach": None, "capturable": False, "differentiable": False, "fused": None},
    "lr_groups": LR_GROUPS,
    "warmup_ratio": WARMUP_RATIO, "warmup_rounding": "ceil",
    "lr": "first update=min; warmup last=max; cosine last actual update=min",
    "sequence": "native AudioLM: empty pretext, SEP/audio50/SEP, normalized question+ordered options+' answer: '; four separate targets: saved step1/2/3 IDs without EOS, complete normalized answer+EOS",
    "max_sequence_tokens": MAX_TOKENS, "truncation": "forbidden",
    "process_supervision_weight": PROCESS_SUPERVISION_WEIGHT,
    "loss": f"La + {PROCESS_SUPERVISION_WEIGHT} * mean(Lc1,Lc2,Lc3); each branch shifted CE/token mean; one joint forward/backward per source sample; all base params get total; tail LoRA only in Lc",
    "step_eos": False, "answer_eos": True, "step_body_max_tokens": 60,
    "joint_views": "three independent teacher-forced step streams plus answer; same audio/question/ordered options; no gold CoT in answer input",
    "audio": "SoundFile FP32 -> each-channel16k -> native mono/first30/right-pad480000 -> Whisper features",
    "sampling": "each epoch exact retained index permutation after unmapped-audio filtering; no replacement, padding or dropped tail",
    "audio_mapping_policy": MAPPING_POLICY,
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


def lr_at(completed, g, group="other"):
    """LR for the next real update (zero-based completed-update cursor)."""
    index = min(completed, g["total_steps"] - 1)
    minimum, maximum = LR_GROUPS[group]["min_lr"], LR_GROUPS[group]["max_lr"]
    warm = g["warmup_steps"]
    if index < warm:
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
             ROOT / "run_samsone356m_cot3_l14_25x4_lora_3090.sh", PACKAGE / "run.sh"]
    paths += [ROOT / "samsone_stage1" / name for name in
              ("runtime.py", "common.py", "audio.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT / "samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT / "samsone_stage1/assets/whisper-tiny").glob("*.json"))
    paths += list((PACKAGE / "assets").rglob("*.json")) + [PACKAGE / "upstream_assets.json"]
    paths += [ROOT / "audiomcq_cot3" / name for name in ("__init__.py", "common.py", "audit.py", "samsone_text.py")]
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
