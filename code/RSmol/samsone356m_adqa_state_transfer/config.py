"""Fixed 108-condition protocol. Baselines are additional to these interventions."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis.config import MODELS, checkpoint

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
NAMESPACE='samsone356m_adqa_loop_state_transfer_fp32_step12789_v1'
WORLD,ROWS,SEED,OFFSET=4,3000,1234,52
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
LAYERS=tuple(range(14,26))
REGIONS=('audio','options','readout')
SCHEDULE=tuple(range(1,14))+tuple(range(14,26))*3+tuple(range(26,33))


def conditions():
    return [dict(id=f'pass{t}_L{k:02d}_{r}',donor_pass=t,physical_layer=k,
                 donor_logical_layer=k+12*(t-1),region=r,recipient_suffix=list(range(k+1,33)),
                 capture='post_complete_block_before_gate')
            for t in (1,2,3) for k in LAYERS for r in REGIONS]


def protocol():
    return dict(schema='adqa_cross_model_postblock_transfer_v1',workers=WORLD,models=MODELS,
        dtype='float32',autocast=False,tf32=False,seed=SEED,use_cache=False,generation=False,
        prompt='native_original_question_options_then_exact_space_answer_colon_space',instruction=None,
        scoring='next_token_valid_original_option_letters_conditional_softmax_gold_set',
        selection='all_Full_correct_on_fresh_unmodified_native_first_letter_baseline',expected_selected_diagnostic=990,
        selection_groups='one_combined_cohort_no_Fullonly_bothcorrect_split',
        regions=dict(audio=list(range(1,51)),options='all_nonempty_original_label_delimiter_body_BPE_positions',
                     readout='last_prompt_position_predicting_next_token_no_answer_fed'),
        physical_layers=list(LAYERS),donor_passes=[1,2,3],donor_schedule=list(SCHEDULE),gate_after=[25,37,49],
        patch='replace_rows_in_clean_Full_postblock_state_then_Full_complete_sequence_suffix',
        boundary='post_attention_and_MLP_residual_pre_final_norm_L25_before_gate',
        other_positions='exact_clean_Full_state_at_same_layer',alignment='same_original_token_positions',
        donor='clean_Loop_with_own_trained_projector_natural_gates',recipient='fine_tuned_Full32_with_own_projector',
        controls='pass1_compatibility_baseline_plus_Full_self_patch_and_native_forward_diagnostics',
        numeric_control_policy='diagnostic_only_no_thresholds',audio_hash_verification='disabled_relative_path_only',
        primary_comparisons=['pass2_minus_pass1','pass3_minus_pass1'],bootstrap='paired_question_pointwise_95CI')
