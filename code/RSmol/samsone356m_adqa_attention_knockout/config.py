"""ADQA native32 four-path contract; each allocated job uses one GPU."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_s2_eval.registry import checkpoint
from . import paths

PACKAGE=Path(__file__).resolve().parent
ROOT,REMOTE=common.ROOT,common.REMOTE
MODELS=('original','full_s2')
PATHS=('question_to_options','question_to_answer','audio_to_answer','audio_to_question')
WORLD,LAYERS,OFFSET,SEED=1,32,52,1234
INSTRUCTION='Reply only with the correct option letter.'
INITIAL=REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINED=checkpoint('full')


def namespace(width):
    return f'samsone356m_adqa_attention_knockout_fp32_k{width}_v1_1gpu'


def conditions(width=9,intervention=None):
    if width not in (1,9):raise ValueError('only k1 and k9 registered')
    selected=PATHS if intervention is None else (intervention,)
    if any(p not in PATHS for p in selected):raise ValueError('unknown intervention')
    values=[dict(id='baseline',path='baseline',center=None,start=None,end=None,layers=[])]
    for path in selected:
        for center in range(1,33):
            start,end=max(1,center-width//2),min(32,center+width//2)
            values.append(dict(id=f'{path}_L{center:02d}',path=path,center=center,start=start,
                               end=end,layers=list(range(start,end+1))))
    return values


def edges(record,path):
    """Return target query indices, source key indices. No GT is accessed."""
    question,options,answer=record['question_positions'],record['option_union'],record['readout']
    for positions in (question,options):
        if (not positions or len(set(positions))!=len(positions) or
                any(type(i) is not int or not OFFSET<=i<answer for i in positions)):
            raise ValueError('invalid question/options token inventory')
    if type(answer) is not int or set(question)&set(options) or max(question)>=min(options):
        raise ValueError('question/options/readout must be disjoint and causal')
    audio=list(range(1,51))
    routes={'baseline':([],[]),'question_to_options':(options,question),
            'question_to_answer':([answer],question),'audio_to_answer':([answer],audio),
            'audio_to_question':(question,audio),'reverse_null':(audio,options)}
    if path not in routes:raise ValueError('unknown attention path')
    queries,keys=routes[path]
    if path!='reverse_null' and queries and max(keys)>=min(queries):
        raise ValueError('registered intervention must remove reachable causal edges')
    return queries,keys


def protocol(width=9):
    return dict(schema='samsone356m_adqa_attention_knockout_v1',width=width,
        centers=list(range(1,33)),paths=list(PATHS),input_path_policy=paths.POLICY,
        audio_identity='dataset_relative_full_path',audio_hash_verification='disabled_user_requested',
        numeric_control_policy='diagnostic_only_no_thresholds',gold_policy='all_matching_nonempty_original_slots_sum_probability_filter_unmatched',
        cohort='complete_ADQA_eval3000_original_order_no_performance_screening',
        cluster_unit='dataset_relative_audio_path',physical_layers=32,hidden=960,query_heads=15,kv_heads=5,
        parameters='float32',forward='float32_no_autocast',tf32=False,seed=SEED,
        frontend=dict(common.BACKEND),audio_samples=480000,audio_tokens=50,prefix='SEP_audio50_SEP_text',
        text_offset=52,prompt_instruction=INSTRUCTION,
        normalization='native_lowercase_ASCII_then_exact_space_answer_colon_space',
        question_tokens='question_body_and_punctuation',option_tokens='nonempty_original_slot_label_delimiter_body',
        audio_positions=list(range(1,51)),readout='last_valid_prompt_query_predicting_first_label_no_teacher_forcing',
        use_cache=False,generation=False,attention='sdpa_explicit_4d_additive_causal_all_heads',
        knockout='target_query_source_key_pre_softmax_negative_infinity',
        scoring='valid_bare_lowercase_labels_correct_slot_set_probability_sum',metric='ko_minus_baseline_probability_pp')
