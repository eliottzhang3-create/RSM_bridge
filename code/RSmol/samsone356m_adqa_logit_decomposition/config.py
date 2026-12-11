"""Fixed original Loop checkpoint, full ADQA and three post-gate real-coda exits."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis.config import checkpoint as old_checkpoint

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
NAMESPACE='samsone356m_adqa_logit_radial_angular_fp32_step12789_v1'
ROWS,VOCAB,OFFSET,WORLD,SEED=3000,34111,52,1,1234
REGIONS=('audio','options','readout')
EXITS=('T1','T2','T3')
PAIRS=((1,2),(2,3),(1,3))
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
SCHEDULE=tuple(range(1,14))+tuple(range(14,26))*3


def checkpoint():return old_checkpoint('loop')


def protocol():
    return dict(schema='adqa_real_coda_radial_angular_shapley_v1',workers=1,rows=ROWS,vocab=VOCAB,
        checkpoint=checkpoint().as_posix(),model='l14_25x3_concat_gate',step=12789,dtype='float32',autocast=False,tf32=False,
        seed=SEED,use_cache=False,generation=False,prompt='native_question_original_options_exact_space_answer_colon_space',
        instruction=None,selection='all3000_no_outcome_selection',exits=list(EXITS),anchor='H1_H2_H3_after_original_trained_gate',
        readout='full_sequence_L26_32_final_RMSNorm_real_head_last_prompt_position',shared_blocks=49,coda_blocks=21,
        formal_block_calls_per_question=70,formal_gate_calls=3,formal_norm_head_calls=3,
        scoring='next_valid_original_option_letter_gold_set_not_complete_answer_text',
        empty_slots='preserve_original_numbering_exclude_from_candidates',gold='all_normalized_GT_matching_nonempty_original_slots',
        centering='subtract_mean_of_valid_option_logits_per_question_per_exit',
        pairs=[list(x) for x in PAIRS],corners='F_ab=F(softmax(radius_a*direction_b))',
        decomposition='symmetric_two_factor_Shapley_radius_plus_direction_equals_actual_delta',
        interaction='Ftt-Fts-Fst+Fss_separate_not_added_to_Shapley',
        nll='conditional_gold_set_and_full_vocab_gold_set_stable_logsumexp',
        leakage='full_nll=conditional_nll-log_label_mass',
        margins=['margin_top1_max_gold_minus_max_valid_wrong','margin_set_LSE_gold_minus_LSE_valid_wrong'],
        alpha_groups=['projection_amplified_alpha_gt1','positive_projection_alpha_le1','nonpositive_projection_alpha_le0'],
        alpha_note='alpha=radius_ratio*cosine; group_does_not_assert_norm_shrink_or_top1_reversal',
        undefined='zero_centered_norm_mark_null_no_epsilon_no_direction_fabrication',
        bootstrap='10000_seed1234_question_paired_pointwise95CI',numeric_controls='diagnostic_only_no_thresholds',
        frontend=dict(common.BACKEND),audio_hash_verification='disabled_relative_path_only')
