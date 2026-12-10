"""Fixed schema10 checkpoint,43 logical blocks,69 attention calls; grouped repeats."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
WORLD,LAYERS,OFFSET,SEED=1,43,52,1234
PATHS=('audio_to_options','options_to_answer')
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINED=REMOTE/'outputs/RSmol/samsone356m_s2_l18_28x2_hybrid_attn2_fp32_2epochs_gbs64_v1/formal_20261210_013403660379866/formal/checkpoints/model--step-8526.ckpt'
MMAR_GROUPS={'Signal Layer':43,'Perception Layer':404,'Semantic Layer':412,'Cultural Layer':137}
# Source1000 counts are checked before the fixed995 eligibility seal.
SOURCE_GROUPS=dict(MMAR_GROUPS,**{'Semantic Layer':412,'Cultural Layer':141})
BLOCKS=tuple((p,1) for p in range(1,29))+tuple((p,2) for p in range(18,29))+tuple((p,1) for p in range(29,33))
SCHEDULE=tuple(p for p,g in BLOCKS)
INNER=(10,13,14,15,17,18,19,*range(22,32))
LATE=tuple(range(25,32))
STAGES=(('front',1,17),('core_pass1',18,28),('core_pass2',29,39),('tail',40,43))
GATES=(28,)  # delta reentry boundary, not a concat gate
DOUBLED=tuple(i for i,(p,g) in enumerate(BLOCKS,1) if p in INNER)
ATTENTIONS=tuple((i,p,g,r) for i,(p,g) in enumerate(BLOCKS,1) for r in ((1,2) if p in INNER else (1,)))
SCHEMA='hybrid_mmar_logical_grouped_attention_knockout_v1'
assert len(BLOCKS)==43 and len(ATTENTIONS)==69 and len(DOUBLED)==26


def namespace(width=9):
    if width not in (5,9):raise ValueError('only k5/k9 registered')
    return f'samsone356m_hybrid_mmar_attention_knockout_fp32_k{width}_step8526_grouped_v1'


def coordinates(layers):
    return [dict(logical=i,physical=SCHEDULE[i-1],outer=BLOCKS[i-1][1],
        stage=next(n for n,a,b in STAGES if a<=i<=b),attention_passes=2 if i in DOUBLED else 1,
        inner_prefix=('through_colon' if SCHEDULE[i-1] in LATE else 'audio_only') if i in DOUBLED else None)
        for i in layers]


def annotate(layers):
    return dict(coordinates=coordinates(layers),doubled_logical_layers=[i for i in layers if i in DOUBLED],
        selected_attention_calls=sum(2 if i in DOUBLED else 1 for i in layers),
        crossed_stage_boundaries=[b for _,_,b in STAGES[:-1] if b in layers and b+1 in layers],
        crosses_reentry=28 in layers and 29 in layers,crosses_recombine=39 in layers and 40 in layers)


def conditions(width=9,path='audio_to_options'):
    namespace(width)
    if path not in PATHS:raise ValueError('registered path required')
    values=[dict(id='baseline',path='baseline',kind='baseline',center=None,start=None,end=None,layers=[],**annotate([]))]
    for center in range(1,44):
        start,end=max(1,center-width//2),min(43,center+width//2);layers=list(range(start,end+1))
        values.append(dict(id=f'{path}_L{center:02d}',path=path,kind='window',center=center,start=start,end=end,
                           layers=layers,**annotate(layers)))
    return values


def protocol(width=9,path='audio_to_options'):
    conditions(width,path)
    return dict(schema=SCHEMA,width=width,path=path,workers=1,centers=list(range(1,44)),
        physical_layers=32,logical_layers=43,attention_calls=69,ffn_calls=43,final_norm_calls=1,
        schedule=[list(v) for v in BLOCKS],stages=[dict(name=n,start=a,end=b) for n,a,b in STAGES],
        doubled_logical_layers=list(DOUBLED),reentry_after_logical=28,recombine_after_logical=39,
        grouping='logical_block_selects_main_and_inner_together; outer_visits_independent',
        late_inner='physical25-31_answer_only; audio_to_options_has_zero_target_edges',
        learned_parameters='schema10 all banks/gates/delta/projector restored; no gate overrides',
        dtype='float32',autocast=False,tf32=False,seed=1234,query_heads=15,kv_heads=5,
        frontend=dict(common.BACKEND),audio_samples=480000,audio_tokens=50,text_offset=52,
        audio_positions=list(range(1,51)),audio_hash_verification='disabled_user_requested',
        input_path_policy='remote_home_aliases_v1',gold_policy='filter_unmatched_gt_v1',
        cohort='same_prior_Full995_ID_order_categories_exclusions',prompt_instruction=None,
        prompt_mode='native_question_options_answer_cue_only',
        normalization='native_lowercase_ASCII_then_exact_space_answer_colon_space',
        option_tokens='nonempty_original_slot_label_delimiter_body',
        readout='original_post_colon_prompt_space_predicting_first_label_no_teacher_forcing',
        use_cache='no_external_cache; fresh original internal Prefix KV per condition',generation=False,
        attention='SDPA_global_causal_additive_mask_sliced_to_each_actual_suffix_query',
        knockout='all15_query_heads_pre_softmax_negative_infinity; preserve absent_queries',
        primary_metric='ko_minus_baseline_accuracy_pp',secondary_metric='ko_minus_baseline_gold_probability_pp',
        scoring='valid_bare_lowercase_single_label_renormalized',
        numeric_control_policy='diagnostic_only_no_thresholds',cluster_unit='canonical_audio_path')


def call_metadata(logical,physical,outer,repeat):
    return dict(logical=logical,physical=physical,outer=outer,repeat=repeat,
        bank=('primary' if outer==1 else 'outer_g2') if repeat==1 else f'inner_g{outer}')


def expected_mask_audit(record,condition):
    width=record['readout']+1;p=record['answer_prefix_length'];selected=set(condition['layers']);calls=[]
    for logical,physical,outer,repeat in ATTENTIONS:
        if logical not in selected:continue
        start=(0 if outer==1 else 52) if repeat==1 else (p if physical in LATE else 52)
        if condition['path']=='audio_to_options':
            queries=[q for q in record['option_union'] if q>=start];keys=list(range(1,51))
        elif condition['path']=='options_to_answer':queries=[record['readout']];keys=record['option_union']
        else:queries,keys=[],[]
        calls.append(dict(**call_metadata(logical,physical,outer,repeat),query_start=start,query_length=width-start,
            target_query_count=len(queries),target_key_count=len(keys),removed_edges_per_head=len(queries)*len(keys)))
    return dict(selected_layers=condition['layers'],query_heads=15,logical_calls=43,attention_calls=69,ffn_calls=43,
        final_norm_calls=1,reentry_after_logical=28,reentry_calls=1,
        selected_attention_calls=len(calls),effective_attention_calls=sum(c['removed_edges_per_head']>0 for c in calls),
        zero_target_calls=[c for c in calls if c['removed_edges_per_head']==0],
        removed_edges_per_head_total=sum(c['removed_edges_per_head'] for c in calls),masked_calls=calls)
