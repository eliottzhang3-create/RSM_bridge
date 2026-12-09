"""L18-28 block T2, L8-17/L29-31 attention T2, two prefix boundaries."""
from __future__ import annotations
import math
from pathlib import Path
from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_s2_l18_28x2_attn2_dual_prefix_fp32_2epochs_gbs64_v1"
DEFAULT_DATA = BASE + "/data/Mizar/s2_samsone_paths_filtered_v2"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 2, 4, 2, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
AUDIO_PREFIX = 52
CORE_START, CORE_END, PASSES = 17, 28, 2
INNER_LAYERS = (*range(7, 17), *range(28, 31))
LATE_LAYERS = tuple(range(28, 31))
BLOCK_SCHEDULE = tuple((i, 1) for i in range(28)) + tuple((i, 2) for i in range(17, 28)) + tuple((i, 1) for i in range(28, 32))
SCHEDULE = tuple(i for i, _ in BLOCK_SCHEDULE)
INNER_PATHS = tuple((i, g) for i, g in BLOCK_SCHEDULE if i in INNER_LAYERS)
ATTENTION_SCHEDULE = tuple((i, g, r) for i, g in BLOCK_SCHEDULE
                           for r in ((1, 2) if i in INNER_LAYERS else (1,)))
assert not set(INNER_LAYERS).intersection(range(CORE_START, CORE_END))
assert len(BLOCK_SCHEDULE) == 43 and len(ATTENTION_SCHEDULE) == 56 and len(INNER_PATHS) == 13


def gate_key(i, g):
    return f"layer{i}_g{g}"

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
    trainable=["projector.*", "all32 primary seven-projection LoRA16/32/drop0",
               "core11 outer_g2 seven-projection independent LoRA16/32/drop0",
               "13 inner attention paths qkvo independent LoRA8/16/drop0.05",
               "one reentry W/RMSNorm/beta/step", "13 independent inner sigmoid channel gates"],
    frozen=["Whisper/pooler", "SEP", "all32 original blocks/norm", "embedding/tied head", "final norm"],
    projector_dropout=.5, physical_layers=32, logical_calls=43, attention_calls=56, ffn_calls=43,
    recurrence=dict(core_zero_based=list(range(17, 28)), outer_passes=2,
        inner_zero_based=list(INNER_LAYERS), late_zero_based=list(LATE_LAYERS),
        block_schedule=[list(x) for x in BLOCK_SCHEDULE], attention_schedule=[list(x) for x in ATTENTION_SCHEDULE],
        outer_prefix="SEP/audio50/SEP only; initial main-attention post-RoPE KV",
        outer_target="all text including question/options/cue/answer",
        early_inner_prefix="audio52 only", late_inner_prefix="audio + question/options + cue through colon",
        late_inner_target="native post-colon prompt space predicting first answer token + full answer/EOS",
        late_inner_kv="this upper physical layer's own primary post-RoPE KV after core pass2; never another layer's KV",
        reentry="U2=U1+sigmoid(beta2)*RMSNorm(Linear(Y1-U1))+e2; text only",
        reentry_initialization="W=I/no bias; RMS gamma1 eps1e-5; beta logit0/effective0.5; one e0",
        inner="Z=X+Attn1(input_norm(X)); Zr2=Zr+sigmoid(alpha_l_g)*Attn2(input_norm(Zr)|current_prefix); one FFN after",
        inner_gate="13 independent [1,1,960], logit -2", detach=False,
        exit="concat first outer audio EXIT and second outer text EXIT; no exit gate",
        lora="exclusive base + single bank; primary/outer_g2 r16 alpha32 drop0; inner r8 alpha16 drop.05; all B0",
        cache="fresh single-update containers; no cross-forward storage; graph-attached read-only sliced prefixes",
        bidirectional_options=False, final_norm_calls=1),
    lr_groups=LR_GROUPS, projector_lr="cosine first2e-5 to last2e-6; no warmup",
    other_lr="ceil5% warmup first1e-6 to1e-4; cosine last1e-5", warmup_ratio=WARMUP_RATIO,
    adamw=dict(betas=[.9, .999], eps=1e-8, weight_decay=.01),
    sequence="audio52 fixed + context through colon left-pad + post-colon space/answer right-pad; cumsum real positions",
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
        PACKAGE / "upstream_assets.json", ROOT / "run_samsone356m_s2_l18_28x2_attn2_dual_prefix_3090.sh"]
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
