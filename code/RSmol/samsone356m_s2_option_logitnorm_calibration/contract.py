"""Dependency-light phase-one identities; this package cannot launch training."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
NAMESPACE = 'samsone356m_option_logitnorm_calibration_released_fp32_n1000_seed1234_v1'
DEFAULT_DATA = REMOTE / 'data/Mizar/s2_samsone_paths_filtered_v2'
DEFAULT_CHECKPOINT = REMOTE / 'models/Samsone/samsone_356m_model_bf16.ckpt'
DEFAULT_TEXT = PACKAGE / 'assets/smollm2-360m'
DEFAULT_WHISPER = ROOT / 'samsone_stage1/assets/whisper-tiny'
DEFAULT_OUTPUT = REMOTE / 'outputs/RSmol' / NAMESPACE
SAMPLES, SEED, VOCAB, OFFSET, MAX_TOKENS = 1000, 1234, 34111, 52, 500
CORE_START, CORE_END, PASSES = 13, 25, 3
SCHEDULE = tuple(range(13)) + tuple(range(13, 25)) * 3 + tuple(range(25, 32))
EXITS = ('T1', 'T2', 'T3')
EPSILON = 1e-4
LETTER_WEIGHTS = (.07, .29, .64)
TEXT_BETA = 1.0


def protocol():
    return dict(schema='released_fresh_gate_option_logitnorm_calibration_v1', phase=1,
        samples=SAMPLES, seed=SEED, sampling='python_random_sample_without_replacement_draw_order',
        pool='sealed_S2_training_only_no_outcome_filter_no_replacement_on_failure',
        initialization='complete_released_Samsone356M_not_step12789',
        gate=dict(weight=0.0, bias=-2.0, shared=True, calls=3, scope='all_sequence_positions'),
        dtype='float32', autocast=False, tf32=False, use_cache=False, gradients=False,
        model_mode='eval', optimizer_created=False, training_implemented=False,
        physical_layers=32, logical_T3_layers=56, formal_blocks=70,
        shared_blocks=49, coda_blocks=21, final_norm_calls=3, head_calls=3,
        anchors='H1_H2_H3_after_fresh_gate', coda='complete_sequence_L26_32_shared_weights',
        prompt='unchanged_native_S2_input_normalized_then_exact_space_answer_colon_space',
        readout='last_prompt_token_predicting_first_bare_original_option_letter',
        calibration_input='prompt_only_verified_against_original_teacher_forcing_prefix',
        vocab=VOCAB, candidate_scope='valid_original_slot_bare_letter_tokens',
        gold='explicit_gold_index_plus_original_case_whitespace_equivalent_gold_text_slots',
        radius_statistic='equal_question_T1_valid_option_centered_L2_median_and_Q75',
        norm_threshold=EPSILON, radius_bounds_in_median_units=[.9, 1.5],
        radius_selection='USER_ONLY_NO_AUTOMATIC_R_OR_TAU',
        audio='SoundFile_FP32_each_channel16k_mono_first30s_or_right_pad480000_Whisper50',
        audio_content_hash=False, audio_predecode=False, numerical_controls='diagnostic_only_no_thresholds',
        future_loss=dict(letter_weights=list(LETTER_WEIGHTS), text_beta=TEXT_BETA,
            letter='per_sample_weighted_three_exit_full_vocab_LogitNorm_gold_set_CE',
            text='T3_raw_logits_token_mean_after_first_letter_including_separator_body_EOS',
            denominators='independent_letter_sample_mean_and_T3_remaining_token_mean',
            denominator_detach=False, additional_penalties=False, inference_rescaling=False))


def source_inventory():
    """Only actual dependencies, normalized LF for Windows/GitHub/Linux stability."""
    from .io import sha_bytes
    paths = list(PACKAGE.rglob('*.py')) + list((PACKAGE / 'assets').rglob('*.json'))
    paths += [PACKAGE / n for n in ('native_template.json', 'native_sources.json', 'upstream_assets.json', 'run.sh')]
    paths += [ROOT / f'run_samsone356m_option_logitnorm_calibration_{gpu}.sh' for gpu in ('4090', '3090')]
    for name in ('samsone_stage1', 'samsone_s2_data_prepare', 'mizar_s3_data_prepare'):
        paths += list((ROOT / name).rglob('*.py'))
    paths += list((ROOT / 'samsone_stage1/assets').rglob('*.json'))
    paths += [ROOT / 'samsone_stage1' / n for n in ('prune_map.json', 'upstream_manifest.json')]
    paths += [ROOT / 'scripts/audit_mizar_s1_raw_audio.py']
    return {p.relative_to(ROOT).as_posix(): sha_bytes(p.read_bytes().replace(b'\r\n', b'\n'))
            for p in sorted(set(paths))}


def source_identity():
    from .io import digest
    return digest(source_inventory())
