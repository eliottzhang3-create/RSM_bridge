"""Six retained-update sets plus the unchanged all-three baseline; no all-zero arm."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_s2_concat_gate_eval.registry import checkpoint

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
NAMESPACE='samsone356m_mmar_option_gate_retained_updates_fp32_step12789_native_v1'
WORLD,ROWS,VOCAB,OFFSET,SEED=1,995,34111,52,1234
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINED=checkpoint('l14_25x3_concat_gate')
MMAR_GROUPS={'Signal Layer':43,'Perception Layer':404,'Semantic Layer':412,'Cultural Layer':141}
EXITS=('T1','T2','T3')


def conditions():
    sets=((1,2,3),(1,),(2,),(3,),(1,2),(1,3),(2,3))
    return [dict(id='baseline' if len(s)==3 else 'keep_'+''.join(map(str,s)),kept_updates=list(s),
                 zeroed_updates=[t for t in (1,2,3) if t not in s]) for s in sets]


def protocol():
    return dict(schema='mmar_options_retained_gate_updates_v1',workers=1,rows=ROWS,vocab=VOCAB,
        checkpoint=TRAINED.as_posix(),model='l14_25x3_concat_gate',step=12789,conditions=conditions(),exits=list(EXITS),
        dtype='float32',autocast=False,tf32=False,seed=SEED,use_cache=False,generation=False,
        prompt='native_question_original_options_then_exact_space_answer_colon_space',instruction=None,
        selection='original_MMAR1000_unique_valid_GT_same995_as_prior_native_knockout',
        options='all_nonempty_original_label_delimiter_body_BPE_positions_all960_channels',
        intervention='selected_pass_Options_post_sigmoid_effective_gate_zero_copy_current_pass_entry',
        retained_gate='actual_learned_tensor_no_override',other_positions='natural_learned_gate_on_current_intervened_trajectory',
        interpretation='boundary_update_bypass_not_within_pass_freeze_not_only_Answer_updates',
        recomputation='all_core_blocks_and_natural_gates_recomputed_per_condition_no_clean_Ct_Gt_reuse',
        front='L1_13_shared_once_per_incomplete_question',per_condition_core_blocks=36,per_condition_coda_blocks=21,
        per_condition_formal_blocks=57,per_question_complete_blocks=412,
        logical_gate_after=[25,37,49],anchors='post_gate_H1_H2_H3',
        readout='full_sequence_same_L26_32_final_RMSNorm_head_last_prompt',
        scoring='next_valid_original_option_letter_not_complete_option_text_or_free_generation',
        margins=['margin_top1','margin_set'],nll=['conditional_gold_set','full_vocab_gold_set'],
        numeric_controls='diagnostic_only_no_thresholds',bootstrap='10000_seed1234_question_paired_pointwise95CI',
        frontend=dict(common.BACKEND),audio_hash_verification='disabled_relative_path_only')
