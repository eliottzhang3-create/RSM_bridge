"""Same-model, stage-matched Audio50 recovery; selection uses final decisions only."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_s2_concat_gate_eval.registry import checkpoint

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
NAMESPACE='samsone356m_mmar_silence_audio_state_restore_fp32_step12789_native_v1'
ROWS,VOCAB,OFFSET,SEED=995,34111,52,1234
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINED=checkpoint('l14_25x3_concat_gate')
EXITS=('T1','T2','T3')
BASE_NAMES=tuple(f'{mode}_{e}' for mode in ('normal','silent') for e in EXITS)


def conditions():
    return [dict(id='R'+str(t),entry=t-1,start_pass=t,logical_before=14+12*(t-1),exits=['T'+str(j) for j in range(t,4)],
        core_blocks=12*(4-t),coda_blocks=7*(4-t),formal_blocks=19*(4-t)) for t in (1,2,3)]+[
        dict(id='R_tail',entry=3,start_pass=4,logical_before=50,exits=['T3'],core_blocks=0,coda_blocks=7,formal_blocks=7)]


def names(eligible):
    return list(BASE_NAMES)+([c['id']+'_'+e for c in conditions() for e in c['exits']] if eligible else [])


def protocol():
    return dict(schema='mmar_silence_audio_restore_v1',rows=ROWS,vocab=VOCAB,workers=1,checkpoint=TRAINED.as_posix(),step=12789,
        model='l14_25x3_concat_gate',dtype='float32',autocast=False,tf32=False,seed=SEED,use_cache=False,generation=False,
        cohort='same_original_MMAR995_unique_valid_GT_ids_order_categories_as_native_knockout',
        prompt='native_question_original_options_exact_space_answer_colon_space',instruction=None,
        scoring='next_valid_option_letter_not_complete_text_or_free_generation',
        selection='normal_T3_correct_and_silent_T3_wrong_only_no_probability_gap_filter_no_cap',
        baseline_modes=['normal','silent'],baseline_exits=list(EXITS),
        silence='zero_each_native_post_resample_mono_crop_pad_FP32_waveform_preserve_exact_per_question_mask_then_original_Whisper_projector',
        shared_silence_encoding=False,audio_positions=list(range(1,51)),excluded_from_patch=['SEP0','SEP51','Question','Options','answer_cue_readout'],
        conditions=conditions(),patch='one_time_same_question_same_depth_post_gate_Ht_Audio50_before_next_pass_previous_is_saved',
        gates='all_original_learned_gates_on_current_intervened_trajectory_no_overrides',
        coda='full_sequence_L26_32_final_RMSNorm_head_last_prompt',
        formal_blocks='140_per_screened_question_plus121_per_selected_question',
        exits='6_per_screened_question_plus7_per_selected_question',
        controls='first12_original_baselines_and_first12_selected_restore_original_forward_self_patch_full_state_patch',
        numeric_controls='diagnostic_only_no_thresholds',
        bootstrap='10000_seed1234_question_paired_pointwise95CI_conditional_on_selected_cohort',
        frontend=dict(common.BACKEND),audio_hash_verification='disabled_relative_path_only')
