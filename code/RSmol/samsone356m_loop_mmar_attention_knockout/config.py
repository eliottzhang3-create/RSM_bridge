"""Fixed MMAR/Loop k9 protocol, explicit 56-call execution coordinates."""
from itertools import combinations
from pathlib import Path
from samsone_stage1 import common
from samsone356m_s2_concat_gate_eval.registry import checkpoint

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
MODELS=('loop',)
TASKS=('mmar',)
PATHS=('audio_to_options','options_to_answer')
WORLD,LAYERS,OFFSET,SEED=1,56,52,1234
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINED=checkpoint('l14_25x3_concat_gate')
MMAR_GROUPS={'Signal Layer':43,'Perception Layer':404,'Semantic Layer':412,'Cultural Layer':141}
SCHEDULE=tuple(range(1,14))+tuple(range(14,26))*3+tuple(range(26,33))
STAGES=(('front',1,13),('pass1',14,25),('pass2',26,37),('pass3',38,49),('tail',50,56))
GATES=(25,37,49)
PASS_SETS=tuple(c for n in (1,2,3) for c in combinations((1,2,3),n))


def namespace(width=9):
    if width!=9:raise ValueError('this experiment supports k=9 only')
    return 'samsone356m_loop_mmar_attention_knockout_fp32_k9_step12789_native_v2'


def coordinates(layers):
    return [dict(logical=i,physical=SCHEDULE[i-1],stage=next(n for n,a,b in STAGES if a<=i<=b)) for i in layers]


def annotate(layers):
    segments=[]
    for name,a,b in STAGES:
        selected=[i for i in layers if a<=i<=b]
        if selected:segments.append(dict(stage=name,start=min(selected),end=max(selected),logical_layers=selected,
            physical_layers=[SCHEDULE[i-1] for i in selected]))
    # A boundary is crossed only when both immediately adjacent calls are selected.
    crossed=[b for b in GATES if b in layers and b+1 in layers]
    stage_crossed=[b for _,_,b in STAGES[:-1] if b in layers and b+1 in layers]
    return dict(segments=segments,coordinates=coordinates(layers),crossed_gate_boundaries=crossed,
        crossed_stage_boundaries=stage_crossed,crosses_cycle_boundary=bool([b for b in (25,37) if b in crossed]),
        selected_gate_endpoints=[b for b in GATES if b in layers])


def conditions(width=9):
    namespace(width)
    values=[dict(id='baseline',path='baseline',kind='baseline',center=None,start=None,end=None,layers=[],passes=[],**annotate([]))]
    for path in PATHS:
        for center in range(1,57):
            a,b=max(1,center-4),min(56,center+4);layers=list(range(a,b+1))
            values.append(dict(id=f'{path}_L{center:02d}',path=path,kind='window',center=center,start=a,end=b,
                layers=layers,passes=[],**annotate(layers)))
        for passes in PASS_SETS:
            layers=[i for t in passes for i in range(14+12*(t-1),26+12*(t-1))]
            values.append(dict(id=path+'_passes_'+''.join(map(str,passes)),path=path,kind='pass_set',
                center=None,start=min(layers),end=max(layers),layers=layers,passes=list(passes),**annotate(layers)))
    if len(values)!=127:raise RuntimeError('expected baseline + 112 windows + 14 pass sets')
    return values


def protocol(width=9):
    namespace(width)
    return dict(schema='loop_mmar_logical_attention_knockout_native_v2',width=9,centers=list(range(1,57)),
        paths=list(PATHS),workers=1,physical_layers=32,logical_layers=56,schedule=list(SCHEDULE),
        stages=[dict(name=n,start=a,end=b) for n,a,b in STAGES],gate_after_logical_layers=list(GATES),
        pass_sets=[list(v) for v in PASS_SETS],window='logical_center_pm4_clipped_L1_L56_crossings_retained',
        gates='original_trained_gates_naturally_recomputed_each_condition_no_gate_override',
        dtype='float32',autocast=False,tf32=False,seed=1234,query_heads=15,kv_heads=5,
        frontend=dict(common.BACKEND),audio_samples=480000,audio_tokens=50,text_offset=52,
        audio_positions=list(range(1,51)),audio_hash_verification='disabled_user_requested',
        input_path_policy='remote_home_aliases_v1',gold_policy='filter_unmatched_gt_v1',
        cohort='MMAR1000_original_order_unique_valid_GT_expected_same995_as_prior_Full',
        prompt_instruction=None,prompt_mode='native_question_options_answer_cue_only',normalization='native_lowercase_ASCII_then_exact_space_answer_colon_space',
        option_tokens='nonempty_original_slot_label_delimiter_body',
        readout='last_valid_prompt_query_predicting_first_label_no_teacher_forcing',
        use_cache=False,generation=False,attention='sdpa_explicit_4d_additive_causal_all_heads',
        knockout='target_query_source_key_pre_softmax_negative_infinity_by_logical_call',
        scoring='valid_bare_lowercase_single_label_renormalized',
        score_scope='next_token_option_letters_not_complete_option_text_likelihood',
        primary_metric='ko_minus_baseline_accuracy_pp',secondary_metric='ko_minus_baseline_gold_probability_pp',
        numeric_control_policy='diagnostic_only_no_thresholds',cluster_unit='canonical_audio_path')
