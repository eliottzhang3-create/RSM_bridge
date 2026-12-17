"""Isolated native speech Stage-1 recipe; stdlib-only admission identities."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from aural_data_prepare.prepare import atomic_json, canonical, digest, file_sha256, load_json, regular

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1"
DEFAULT_DATA = BASE + "/data/AURAL_prepared/samsone356m_cot_text_1024_v1"
DEFAULT_AUDIO = BASE + "/data/AURAL_prepared/v1"
DEFAULT_BASE_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_CHECKPOINT = BASE + "/outputs/RSmol/samsone356m_speech_stage1_audio_last2_fp32_epoch1_gbs128_v1/formal_20261217_144141338917589/formal/checkpoints/model--step-3125.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 2, 8, 3, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
MAX_LR, MIN_LR, INITIAL_LR, WARMUP_RATIO = 2e-5, 2e-6, 1e-6, .05
PARAM_GROUPS = ("main", "audio_last2", "gate")
LR_ENDPOINTS = {"main": (INITIAL_LR, MAX_LR, MIN_LR), "audio_last2": (1e-7, 2e-6, 2e-7), "gate": (1e-6, 8e-5, 4e-6)}
CORE_START, CORE_END, PASSES = 13, 28, 2
SCHEDULE = tuple(range(CORE_START)) + tuple(range(CORE_START, CORE_END)) * PASSES + tuple(range(CORE_END, 32))
AUDIO_LAYER_INDICES = (2, 3)
MAX_TOKENS, MAX_GRAD_NORM = 1024, 1.
TASKS = ("EmotionCOT", "HumanSpeech_en", "LIME")
EXPECTED_TASK_ROWS = {"EmotionCOT": 17840, "HumanSpeech_en": 27006, "LIME": 120549}
PROMPT = "think and respond. answer: "
PUBLISHED_CHECKPOINT_SHA256 = "8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8"
RECIPE = {
    "route": ROUTE, "epochs": EPOCHS, "seed": SEED,
    "world_size": WORLD_SIZE, "microbatch": MICRO_BATCH, "accumulation": ACCUMULATION,
    "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False,
    "gradient_clipping": MAX_GRAD_NORM, "use_cache": False, "gradient_checkpointing": False,
    "trainable": ["projector", "all native 32 decoder layers", "LM final norm", "Whisper encoder blocks2,3 including internal norms", "shared token gate"],
    "recurrence": {"layers_one_based": list(range(14, 29)), "passes_total": PASSES,
        "physical_layers": 32, "logical_layers": len(SCHEDULE), "schedule_zero_based": list(SCHEDULE),
        "gate": "g=sigmoid(Linear(current_core_output)); fused=g*current_core_output+(1-g)*this_pass_input",
        "gate_input": "candidate only, hidden960", "gate_shape": "B,T,1 scalar broadcast over channels",
        "gate_shared_between_passes": True, "gate_after_first_pass": True, "gate_calls": PASSES,
        "gate_weight_init": 0., "gate_bias_init": -2., "gate_parameters": 961,
        "scope": "all sequence positions; statistics exclude pad/dummy", "detach": False,
        "final_norm_calls": 1, "gradient": "full autograd sum across shared uses, no pass-count division"},
    "frozen_eval": ["audio conv frontend", "audio positions", "Whisper blocks0,1", "Whisper output layer_norm", "pooler"], "sep_trainable": False,
    "audio_layer_indices": list(AUDIO_LAYER_INDICES), "audio_output_layer_norm_trainable": False,
    "embedding_trainable": False, "tied_output_head_trainable": False,
    "physical_layers": 32, "dropout": 0.,
    "expected_task_rows": EXPECTED_TASK_ROWS,
    "adamw": {"initial_lr": INITIAL_LR, "max_lr": MAX_LR, "min_lr": MIN_LR,
              "named_lr_groups": {key: list(value) for key, value in LR_ENDPOINTS.items()},
              "betas": [.9, .95], "eps": 1e-8, "weight_decay": .01,
              "amsgrad": False, "maximize": False, "foreach": None,
              "capturable": False, "differentiable": False, "fused": None},
    "warmup_ratio": WARMUP_RATIO, "warmup_rounding": "ceil",
    "lr": "continuous across3 epochs; main1e-6->2e-5->2e-6; audio_last2 1e-7->2e-6->2e-7; gate1e-6->8e-5->4e-6",
    "max_sequence_tokens": MAX_TOKENS, "truncation": "forbidden",
    "sequence": "native [SEP][audio50][SEP]think and respond. answer: <think>reasoning</think><answer>response</answer>[EOS0]",
    "fixed_prompt": PROMPT, "target": "<think>{reasoning}</think><answer>{response}</answer>",
    "initialization": "specified completed Stage1 step3125 model only; new Stage2 AdamW/scheduler/RNG",
    "loss": "native HF answer+EOS shifted CE; microbatch token mean, actual microbatch mean, active-rank mean",
    "sampling": "complete deterministic global shuffle seed+epoch each epoch; no resampling, padding or dropped tail",
    "audio": "SoundFile FP32 -> per-channel16k -> native mono/pad480000 -> Whisper; over30 fails, no target truncation",
    "staging": "all unique individual encoded files copied+SHA-verified once per job before probes/updates; no tar",
    "prefetch": "bounded one optimizer window CPU thread prefetch; rank-local decode failure is collective",
}


def identity(path):
    return {"bytes": regular(Path(path)).st_size, "sha256": file_sha256(Path(path))}


def write_json(path, value):
    atomic_json(Path(path), value)


def seal_json(path, value):
    value = dict(value)
    value["seal_sha256"] = digest(value)
    write_json(path, value)
    return value


def load_sealed(path):
    value = load_json(Path(path))
    if value.get("seal_sha256") != digest({k: v for k, v in value.items() if k != "seal_sha256"}):
        raise ValueError(f"invalid speech Stage-1 seal: {path}")
    return value


def geometry(rows, world=WORLD_SIZE, micro=MICRO_BATCH, accumulation=ACCUMULATION):
    if any(type(v) is not int or v <= 0 for v in (rows, world, micro, accumulation)):
        raise ValueError("positive integer training geometry required")
    batch = world * micro * accumulation
    steps = math.ceil(rows / batch)
    total = EPOCHS * steps
    return {"rows": rows, "world_size": world, "microbatch": micro, "accumulation": accumulation,
            "global_batch_size": batch, "epochs": EPOCHS, "steps_per_epoch": steps,
            "total_steps": total, "warmup_steps": min(math.ceil(total * WARMUP_RATIO), max(0, total - 1)),
            "last_update_rows": rows % batch or batch,
            "checkpoint_steps": sorted(set(range(500, total + 1, 500)) | {steps * e for e in range(1, EPOCHS + 1)})}


def lr_at(completed, g, group="main"):
    if group not in PARAM_GROUPS:
        raise ValueError(f"unknown optimizer group: {group}")
    initial, maximum, minimum = LR_ENDPOINTS[group]
    index = min(completed, g["total_steps"] - 1)
    warm = g["warmup_steps"]
    if index < warm:
        return initial + (maximum - initial) * (index / (warm - 1) if warm > 1 else 1.)
    progress = (index - warm + 1) / (g["total_steps"] - warm)
    return minimum + (maximum - minimum) * .5 * (1 + math.cos(math.pi * progress))


def lrs_at(completed, g):
    return {group: lr_at(completed, g, group) for group in PARAM_GROUPS}


def set_optimizer_lrs(optimizer, completed, g):
    if tuple(group.get("name") for group in optimizer.param_groups) != PARAM_GROUPS:
        raise ValueError("optimizer named group order differs")
    values = lrs_at(completed, g)
    for group in optimizer.param_groups:
        group["lr"] = values[group["name"]]
    return values


def cursor(step, g):
    if type(step) is not int or not 0 <= step <= g["total_steps"]:
        raise ValueError("invalid optimizer cursor")
    return divmod(step, g["steps_per_epoch"])


def code_identity():
    paths = [*PACKAGE.glob("*.py"), PACKAGE / "run.sh", ROOT / "run_samsone356m_speech_stage2_l14_28x2_token_gate_3090.sh"]
    paths += list((PACKAGE / "assets").rglob("*.json"))
    paths += [ROOT / "samsone_stage1" / n for n in ("runtime.py", "common.py", "audio.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT / "samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT / "samsone_stage1/assets/whisper-tiny").glob("*.json"))
    paths += list((ROOT / "samsone_speech_stage1_audio").glob("*.py"))
    paths += [ROOT / "samsone_speech_stage1_prepare/__init__.py", ROOT / "samsone_speech_stage1_prepare/audio_info.py",
              ROOT / "aural_data_prepare/__init__.py", ROOT / "aural_data_prepare/prepare.py", ROOT / "aural_data_prepare/text_view.py",
              ROOT / "samsone356m_speech_stage1_audio_last2/contract.py", ROOT / "samsone356m_speech_stage1_audio_last2/__init__.py"]
    return digest({p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                   for p in sorted(set(paths))})
