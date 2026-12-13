"""Recipe and immutable identities; importing this module needs only stdlib."""
from __future__ import annotations

import math
from pathlib import Path

from mizar_s3_data_prepare.io_utils import digest, identity, sha256_file, write_json
from samsone_s2_data_prepare.schema import FORMAT

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = "/hpc_stor03/sjtu_home/jinwei.zhang"
ROUTE = "samsone356m_s2_l14_28x3_delta_logitnorm_r8a16_bm1m2_clip1_fp32_3epochs_gbs64_v1"
DEFAULT_DATA = BASE + "/data/Mizar/s2_samsone_paths_filtered_v2"
DEFAULT_CHECKPOINT = BASE + "/models/Samsone/samsone_356m_model_bf16.ckpt"
DEFAULT_TEXT = str(PACKAGE / "assets/smollm2-360m")
DEFAULT_OUTPUT = BASE + "/outputs/RSmol/" + ROUTE
WORLD_SIZE, MICRO_BATCH, ACCUMULATION, EPOCHS, SEED = 8, 2, 4, 3, 1234
GLOBAL_BATCH = WORLD_SIZE * MICRO_BATCH * ACCUMULATION
MAX_LR, MIN_LR, WARMUP_RATIO = 1e-5, 1e-6, .05
CORE_START, CORE_END, PASSES = 13, 28, 3  # zero-based, exclusive end
SCHEDULE = tuple(range(CORE_START)) + tuple(range(CORE_START, CORE_END))*PASSES + tuple(range(CORE_END, 32))
LR_GROUPS = {"gate": {"max_lr": 4e-5, "min_lr": 2e-6},
             "other": {"max_lr": MAX_LR, "min_lr": MIN_LR}}
MAX_TOKENS = 500
SCHEMA_VERSION = 103
MAX_GRAD_NORM = 1.0
RADIUS, NORM_THRESHOLD = 3.5195, 1e-4
TAU = 1.0 / RADIUS
LETTER_WEIGHTS, TEXT_BETA = (.07, .29, .64), 1.0
VOCAB = 34111
RELEASED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
LOSS_CONTRACT = dict(name='multi_pass_option_subspace_LogitNorm_full_vocab_CE_v1',
    radius=RADIUS, tau_derived=TAU, norm_threshold=NORM_THRESHOLD,
    radius_source='user_confirmed_1p5M_rounded_four_decimals',
    calibration_M=2.3463201714220467, calibration_Q75=3.166687833329156,
    calibration_samples=1000, calibration_seed=1234,
    calibration_released_sha256=RELEASED_SHA256,
    letter_weights=list(LETTER_WEIGHTS), text_beta=TEXT_BETA,
    letter_scope='first_original_option_letter_only_all_three_post_gate_real_codas',
    letter_reduction='sum_weighted_sample_losses_over_actual_global_update_samples',
    text_scope='T3_raw_logits_all_answer_tokens_after_first_letter_including_separator_body_EOS',
    text_reduction='sum_token_CE_over_actual_global_update_remaining_answer_tokens',
    norm_denominator_detached=False, preserve_mean=True, preserve_non_options=True,
    small_norm='identity_when_norm_le_1e-4_no_epsilon',
    gold='valid_original_slots_case_whitespace_equivalent_original_gold_text',
    extra_penalties=False, inference_rescaling=False)
ADAPTER_CONTRACT = dict(rank=8, alpha=16.0, scale=2.0, dropout=0.0,
    layers_one_based=list(range(14,29)), targets=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
    banks=['pass2','pass3'], independent_banks=True, first_pass='base_only', coda='base_only',
    base_trainable=True, A_init='kaiming_uniform', B_init=0.0,
    reentry=dict(formula='U_t=U_previous+sigmoid(b_t)*RMSNorm(P*(Y_previous-U_previous))+e_t',
        scope='all_valid_sequence_positions', projection_shared=True,projection_bias=False,projection_init='identity',
        norm_shared=True,norm_gamma_init=1.0,norm_eps=1e-5,
        gate_logits_init=[-1.0,-2.0],gate_shape='two_independent_hidden_width_vectors',
        step_bias_init=0.0,step_bias_count=2,exits='raw_Y1_Y2_Y3_before_next_reentry'),
    optimizer_group='gate', full_width_lora_parameters=4070400,
    full_width_reentry_parameters=926400,full_width_added_parameters=4996800)
RECIPE = {
    "route": ROUTE, "training_data_format": FORMAT, "epochs": EPOCHS, "seed": SEED,
    "world_size": WORLD_SIZE, "microbatch": MICRO_BATCH, "accumulation": ACCUMULATION,
    "dtype": "float32", "autocast": False, "tf32": False, "grad_scaler": False,
    "gradient_clipping": {"max_grad_norm": MAX_GRAD_NORM, "norm_type": 2.0, "scope": "all_trainable_after_full_GA_and_DDP_sync", "error_if_nonfinite": True}, "use_cache": False, "gradient_checkpointing": False,
    "trainable": ["projector.*", "sep_token", "text_model.* except shared embedding/head weight"], "frozen_eval": ["audio_encoder.*"],
    "embedding_trainable": False, "tied_output_head_trainable": False,
    "sep_trainable": True, "physical_layers": 32, "projector_dropout": .5,
    "adamw": {"max_lr": MAX_LR, "min_lr": MIN_LR, "betas": [.9, .999], "eps": 1e-8,
              "weight_decay": .01, "amsgrad": False, "maximize": False,
              "foreach": None, "capturable": False, "differentiable": False, "fused": None},
    "recurrence": dict(layers_one_based=list(range(14,29)),passes=PASSES,
        schedule_zero_based=list(SCHEDULE),logical_layers=62,first_pass='direct_core_output_no_concat_gate',
        reentry=ADAPTER_CONTRACT['reentry'],gate_calls=2,gate_shared=False,
        detach=False,final_norm_calls=3,shared_gradient='full autograd sum across uses'),
    "lr_groups": LR_GROUPS,
    "warmup_ratio": WARMUP_RATIO, "warmup_rounding": "ceil",
    "lr": "first update=min; warmup last=max; cosine last actual update=min",
    "sequence": "native AudioLM: empty pretext, learned SEP, audio50, learned SEP, normalized prompt + ' answer: ', separately tokenized complete normalized answer + EOS",
    "max_sequence_tokens": MAX_TOKENS, "truncation": "forbidden",
    "adapters": ADAPTER_CONTRACT, "loss": LOSS_CONTRACT, "training_formal_blocks": 70, "inference_T3_blocks": 62,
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
             ROOT / "run_samsone356m_l14_28x3_delta_logitnorm_lora_r8_8gpu_3090.sh", PACKAGE / "run.sh"]
    paths += [ROOT / "samsone_stage1" / name for name in
              ("runtime.py", "common.py", "audio.py", "environment.py", "__init__.py", "prune_map.json", "upstream_manifest.json")]
    paths += list((ROOT / "samsone_stage1/vendor").rglob("*.py"))
    paths += list((ROOT / "samsone_stage1/assets/whisper-tiny").glob("*.json"))
    paths += list((PACKAGE / "assets").rglob("*.json"))
    paths += [PACKAGE / "upstream_assets.json"]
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
