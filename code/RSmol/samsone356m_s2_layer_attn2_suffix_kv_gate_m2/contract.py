"""Selected-layer suffix attention2, separate projector LR and strict identities."""
from __future__ import annotations
import math
from pathlib import Path
from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1"
DEFAULT_DATA = BASE + "/data/Mizar/s2_samsone_paths_filtered_v2"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 2, 4, 2, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
PASSES = 2
LOOP_LAYERS = (9, 12, 13, 14, 16, 17, 18, *range(21, 31))
SCHEDULE = tuple(range(32))
ATTENTION_SCHEDULE = tuple((i, bank) for i in SCHEDULE for bank in
                           (("primary", "attn_t2") if i in LOOP_LAYERS else ("primary",)))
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
    gradient_checkpointing=False, use_cache=False,
    trainable=["projector.*", "all32 primary LoRA16/32 seven projections",
               "selected17 attention-only attn_t2 LoRA8/16", "selected17 channel sigmoid gate logits"],
    frozen=["Whisper/pooler", "SEP", "all32 original blocks/norm", "embedding/tied head", "final norm"],
    projector_dropout=.5, physical_layers=32, logical_calls=32,
    layer_attention=dict(schedule_zero_based=list(SCHEDULE), attention_schedule=[list(x) for x in ATTENTION_SCHEDULE], passes=2,
        selected_zero_based=list(LOOP_LAYERS), selected_one_based=[i+1 for i in LOOP_LAYERS],
        lora="all32 seven targets q/k/v/o/gate/up/down; primary16/32/drop0; A Kaiming/B0",
        second_lora="selected17 q/k/v/o only; attn_t2 rank8/alpha16/drop0.05; A Kaiming/B0",
        initialization_rng_policy="match_delta_reentry_primary_cpu_draw_order_v1",
        extra_initialization="fork CPU RNG after all primary installation; global RNG preserved",
        reference_loop_rank_for_rng_only=8, reentry_parameters=0,
        gate="independent [1,1,960] each selected layer; sigmoid(logit); init -2; no decay",
        formula="Z=X+Attn1(input_norm(X)); Zs2=Zs+sigmoid(alpha)*Attn2(input_norm(Zs)|first_prefix_KV); Y=Z2+FFN(post_norm(Z2))",
        attention_calls=49, ffn_calls=32, prefix_cache="layer-local first-pass post-RoPE KV; attached; fresh container",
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
        PACKAGE / "upstream_assets.json", ROOT / "run_samsone356m_s2_layer_attn2_suffix_kv_gate_m2_3090.sh"]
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
