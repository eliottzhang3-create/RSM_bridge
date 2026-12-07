"""Suffix-KV recipe, separate projector/adapter LR and immutable identities."""
from __future__ import annotations
import math
from pathlib import Path
from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1"
DEFAULT_DATA = BASE + "/data/Mizar/s2_samsone_paths_filtered_v2"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 2, 4, 2, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
CORE_START, CORE_END, PASSES = 17, 28, 3
SCHEDULE = tuple(range(17)) + tuple(range(17, 28)) * 3 + tuple(range(28, 32))
MAX_TOKENS, MAX_PADDED_TOKENS, WARMUP_RATIO = 500, 1000, .05
LR_GROUPS = {
    "projector": dict(max_lr=2e-5, min_lr=2e-6, start_lr=2e-5, weight_decay=.01),
    "projector_no_decay": dict(max_lr=2e-5, min_lr=2e-6, start_lr=2e-5, weight_decay=0.),
    "other": dict(max_lr=1e-4, min_lr=1e-5, start_lr=1e-6, weight_decay=.01),
    "no_decay": dict(max_lr=1e-4, min_lr=1e-5, start_lr=1e-6, weight_decay=0.),
}
RECIPE = dict(route=ROUTE, training_data_format=FORMAT, epochs=EPOCHS, seed=SEED,
    world_size=WORLD_SIZE, microbatch=MICRO_BATCH, accumulation=ACCUMULATION,
    dtype="float32", autocast=False, tf32=False, grad_scaler=False, gradient_clipping=1.,
    gradient_checkpointing=False, use_cache="attached prefix KV within each forward; never across batches",
    trainable=["projector.*", "all32 primary LoRA16/32", "core11 independent loop_t2/t3 LoRA8/16",
               "shared projected-delta RMSNorm/reentry960x960", "two step vectors", "two sigmoid beta channel gates"],
    frozen=["Whisper/pooler", "SEP", "all32 original blocks/norm", "embedding/tied head", "final norm"],
    projector_dropout=.5, physical_layers=32, logical_calls=54,
    recurrence=dict(core_zero_based=list(range(17, 28)), passes=3, prefix="SEP/audio50/SEP/question",
        suffix="ordered options + answer cue + teacher-forced complete answer/EOS during training",
        prefix_kv="pass1 primary; attached; read-only; fresh per-pass container",
        reentry="Delta=S_previous-U_previous; U_next=U_previous+sigmoid(beta_t)*RMSNorm(Linear(Delta))+e_t",
        reentry_initialization="shared W=I960/no bias; shared RMS gamma1 eps1e-5; two beta logits0/effective0.5; e2/e3 zero",
        first_suffix_input="U1=bottom layers0..16 suffix output before first core block",
        exit="Concat(first-pass prefix exit, third-pass suffix exit); no exit gate or S1 mixture", detach=False,
        lora="seven targets; primary16/32/drop0 all32; loop2/3 independent8/16/drop.05; exclusive; all B0",
        bidirectional_options=False, final_norm_calls=1),
    lr_groups=LR_GROUPS, projector_lr="cosine first2e-5 to last2e-6; no warmup",
    other_lr="ceil5% warmup first1e-6 to1e-4; cosine last1e-5", warmup_ratio=WARMUP_RATIO,
    adamw=dict(betas=[.9, .999], eps=1e-8, weight_decay=.01),
    sequence="native normalized pruned BPE; prefix left pad + suffix right pad; cumsum real positions",
    max_sequence_tokens=MAX_TOKENS, max_padded_tokens=MAX_PADDED_TOKENS, truncation="forbidden",
    loss="complete S2 answer + exactly EOS0; supervised predecessors full34111 CE/token mean; actual GA mean then active-rank mean",
    audio="SoundFile FP32 each-channel16k -> mono/first30/right-pad480000 -> Whisper50; audio once",
    sampling="exact epoch permutation; no replacement, padded rows or dropped tail",
    audio_audit="stat only; no full-audio decoding/content hashing")


def geometry(rows, world=WORLD_SIZE, micro=MICRO_BATCH, accumulation=ACCUMULATION):
    if any(type(x) is not int or x <= 0 for x in (rows, world, micro, accumulation)):
        raise ValueError("positive integer training geometry required")
    batch = world * micro * accumulation
    per_epoch = math.ceil(rows / batch)
    total = EPOCHS * per_epoch
    return dict(rows=rows, world_size=world, microbatch=micro, accumulation=accumulation,
        global_batch_size=batch, epochs=EPOCHS, steps_per_epoch=per_epoch, total_steps=total,
        warmup_steps=min(math.ceil(total * WARMUP_RATIO), total - 1), last_update_rows=rows % batch or batch,
        checkpoint_steps=sorted({math.ceil(per_epoch * half / 2) for half in range(1, EPOCHS * 2 + 1)}))


def lr_at(completed, g, group="other"):
    index = min(completed, g["total_steps"] - 1)
    cfg = LR_GROUPS[group]
    if group.startswith("projector"):
        progress = index / max(1, g["total_steps"] - 1)
    else:
        warm = g["warmup_steps"]
        if index < warm:
            if index == warm - 1:
                return cfg["max_lr"]
            return cfg["start_lr"] + (cfg["max_lr"] - cfg["start_lr"]) * index / (warm - 1)
        progress = (index - warm + 1) / (g["total_steps"] - warm)
    if index == g["total_steps"] - 1:
        return cfg["min_lr"]
    return cfg["min_lr"] + (cfg["max_lr"] - cfg["min_lr"]) * .5 * (1 + math.cos(math.pi * progress))


def lrs_at(completed, g):
    return {name: lr_at(completed, g, name) for name in LR_GROUPS}


def cursor(step, g):
    if type(step) is not int or not 0 <= step <= g["total_steps"]:
        raise ValueError("invalid optimizer cursor")
    return divmod(step, g["steps_per_epoch"])


def code_identity():
    paths = [*PACKAGE.glob("*.py"), PACKAGE / "run.sh", PACKAGE / "native_template.json", PACKAGE / "native_sources.json",
        PACKAGE / "upstream_assets.json", ROOT / "run_samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_3090.sh"]
    paths += list((PACKAGE / "assets").rglob("*.json"))
    paths += [ROOT / "samsone_stage1" / name for name in ("runtime.py", "common.py", "audio.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT / "samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT / "samsone_stage1/assets/whisper-tiny").glob("*.json"))
    for folder in ("samsone_s2_data_prepare", "mizar_s3_data_prepare"):
        paths += list((ROOT / folder).glob("*.py"))
    paths += [ROOT / "scripts/audit_mizar_s1_raw_audio.py"]
    return digest({p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n").hex()) for p in sorted(set(paths))})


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
