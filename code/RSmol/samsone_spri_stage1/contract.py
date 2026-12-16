"""Immutable SPRI-4 architecture, precision, optimizer and update schedule."""
from __future__ import annotations

import math
from pathlib import Path

from samsone_spri_stage1_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_spri_stage1_manifest_merge.merge import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2"
DEFAULT_DATA = BASE + "/data/Mizar/samsone134m_spri_stage1_full_single_reasonaqa_v4"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_134m_model_bf16.ckpt"
DEFAULT_TEXT = BASE + "/models/SmolLM2"
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 4, 4, 1, 1234
EXPECTED_ROWS = 1477384
EXPECTED_VIEWS = {"audiomcq_cot": 149899, "audiomcq_mcq": 570625, "reasonaqa_caption": 67855,
                  "reasonaqa_mcq": 348411, "reasonaqa_open_qa": 333969, "reasonaqa_yes_no": 6625}
LB_COEFFICIENT, Z_COEFFICIENT = .01, .0001
PEAKS = {"backbone_decay": 1e-5, "backbone_no_decay": 1e-5,
         "routed_down": 4e-5, "routed_gate_up": 4e-5, "router": 8e-5}
DECAYS = {"backbone_decay": .01, "backbone_no_decay": 0., "routed_down": .01,
          "routed_gate_up": .01, "router": 0.}
RECIPE = {
    "route": ROUTE, "training_data_format": FORMAT, "epochs": EPOCHS, "seed": SEED,
    "world_size": WORLD_SIZE, "microbatch": MICRO_BATCH, "accumulation": ACCUMULATION,
    "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False,
    "gradient_clipping": 1., "use_cache": False, "gradient_checkpointing": False,
    "physical_layers": 30, "moe_layer_indices": list(range(5, 25)), "experts": 4, "top_k": 2,
    "shared_experts": 1, "expert_intermediate_size": 1536, "hidden_size": 576,
    "initialization": {"method": "dense-anchored SVD residual", "rho": 1e-3,
                       "epsilon": 1e-12, "noise_std": 1e-5, "router_std": 1e-3,
                       "partition": "two contiguous singular-index groups, two experts per group",
                       "svd_dtype": "float64", "artifact_dtype": "float32"},
    "dropout": 0., "frozen": ["audio_encoder/pooler", "SEP", "tied_embedding_head"],
    "phase_a": "first floor(10% total updates): Gate/Up grads discarded after synchronization before clip/step",
    "gate_up_local_warmup": "200 points: first=1e-6, last=expert global LR at local endpoint; then global curve",
    "adamw": {"betas": [.9, .999], "eps": 1e-8, "weight_decay_by_role": DECAYS,
              "amsgrad": False, "foreach": False, "fused": False},
    "peak_lr_by_role": PEAKS, "initial_lr": 1e-6, "final_lr_fraction": .1,
    "warmup_ratio": .05, "warmup_rounding": "ceil", "phase_a_rounding": "floor",
    "sequence": "native empty pretext/SEP/audio50/SEP/normalized input+' answer: '/separately encoded full answer or CoT+EOS0",
    "max_sequence_tokens": "native LM config.max_position_embeddings", "truncation": "forbidden",
    "ce": "global effective answer+EOS token mean across ranks and entire optimizer update",
    "aux": "independent rank-local microbatch, valid attention-mask positions, mean20 layers, then mean actual nonempty rank-microbatches",
    "lb": "4*sum_e(count_top2_e/(2*N))*mean_valid_softmax_e", "lb_coefficient": LB_COEFFICIENT,
    "z": "mean_valid(logsumexp(full four router logits)^2)", "z_coefficient": Z_COEFFICIENT,
    "audio": "native SoundFile/16k/mono/first30/right-pad480000/Whisper50",
    "sampling": "one exact global permutation, no replacement, padding, oversampling or dropped tail",
    "staging": "shared-first background raw bytes, all-rank switch at optimizer boundary after full copy, owned tmpfs",
    "diagnostics": {"routing_every": 10, "gradient_ratio_every": 100,
                    "gradient_ratio": "weighted aux gradient=globally reduced total minus independently reduced CE; before clip; all-active and router groups"},
}


def geometry(rows, world=WORLD_SIZE, micro=MICRO_BATCH, accumulation=ACCUMULATION):
    if any(type(x) is not int or x <= 0 for x in (rows, world, micro, accumulation)):
        raise ValueError("positive integer geometry required")
    batch = world * micro * accumulation
    total = math.ceil(rows / batch)
    phase = math.floor(total * .1)
    local_warm = min(200, total-phase)
    return {"rows": rows, "world_size": world, "microbatch": micro, "accumulation": accumulation,
            "global_batch_size": batch, "epochs": 1, "steps_per_epoch": total, "total_steps": total,
            "warmup_steps": min(math.ceil(total*.05), max(total-1, 0)),
            "phase_a_updates": phase, "gate_up_warmup_steps": local_warm,
            "last_update_rows": rows % batch or batch,
            "checkpoint_steps": sorted({*range(1000, total, 1000), *([phase] if phase else []), phase+local_warm, total})}


def global_lr(update, g, peak):
    """One-based actual optimizer-update LR, clamped at the completed horizon."""
    u = min(max(update, 1), g["total_steps"])
    warm = g["warmup_steps"]
    if u <= warm:
        return 1e-6 + (peak-1e-6)*((u-1)/(warm-1) if warm > 1 else 1.)
    progress = (u-warm) / max(g["total_steps"]-warm, 1)
    return .1*peak + .9*peak*.5*(1+math.cos(math.pi*progress))


def lr_at(completed, g, role="backbone_decay"):
    update = min(completed+1, g["total_steps"])
    if role != "routed_gate_up":
        return global_lr(update, g, PEAKS[role])
    phase, warm = g["phase_a_updates"], g["gate_up_warmup_steps"]
    if update <= phase:
        return 1e-6
    if update <= phase+warm:
        target = global_lr(phase+warm, g, PEAKS[role])
        progress = (update-phase-1)/(warm-1) if warm > 1 else 1.
        return 1e-6 + (target-1e-6)*progress
    return global_lr(update, g, PEAKS[role])


def lrs_at(completed, g):
    return {role: lr_at(completed, g, role) for role in PEAKS}


def diagnostic_update(update, g):
    p, end = g["phase_a_updates"], g["phase_a_updates"]+g["gate_up_warmup_steps"]
    return update % 100 == 0 or update in {1, 2, p, p+1, end, end+1, g["total_steps"]}


def cursor(step, g):
    if type(step) is not int or not 0 <= step <= g["total_steps"]:
        raise ValueError("invalid optimizer cursor")
    return divmod(step, g["steps_per_epoch"])


def code_identity():
    paths = [*PACKAGE.rglob("*.py"), PACKAGE/"native_template.json", PACKAGE/"native_sources.json",
             PACKAGE/"parent_sources.json", ROOT/"run_samsone_spri_stage1_3090.sh", PACKAGE/"run.sh"]
    paths += [ROOT/"samsone_stage1"/n for n in ("runtime.py", "common.py", "audio.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT/"samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT/"samsone_stage1/assets/whisper-tiny").glob("*.json"))
    for package in ("samsone_spri_stage1_manifest_merge", "samsone_spri_stage1_manifest_filter", "samsone_spri_stage1_data_prepare", "samsone_s2_data_prepare"):
        paths += list((ROOT/package).glob("*.py"))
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
        raise ValueError("invalid seal: " + str(path))
    return value
