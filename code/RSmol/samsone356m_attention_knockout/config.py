"""Dependency-light immutable experimental contract."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_s2_eval.registry import checkpoint
from . import paths

PACKAGE = Path(__file__).resolve().parent
ROOT, REMOTE = common.ROOT, common.REMOTE
MODELS = ('original', 'full_s2')
TASKS = ('mmar', 'reasonaqa_mcq')
PATHS = ('audio_to_options', 'options_to_answer')
WORLD, LAYERS, OFFSET, SEED = 8, 32, 52, 1234
INSTRUCTION = 'Reply only with the correct option letter.'
INITIAL = REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINED = checkpoint('full')
MMAR_GROUPS = {'Signal Layer':43, 'Perception Layer':404, 'Semantic Layer':412, 'Cultural Layer':141}


def namespace(width):
    return f'samsone356m_attention_knockout_fp32_k{width}_v6_8gpu_no_audio_hash'


def conditions(width=9):
    if width not in (1,9):
        raise ValueError('only registered k1 and k9')
    values = [dict(id='baseline', path='baseline', center=None, start=None, end=None, layers=[])]
    for path in PATHS:
        for center in range(1,33):
            start, end = max(1,center-width//2), min(32,center+width//2)
            values.append(dict(id=f'{path}_L{center:02d}', path=path, center=center,
                               start=start, end=end, layers=list(range(start,end+1))))
    return values


def protocol(width=9):
    return dict(schema='samsone356m_attention_knockout_v2', width=width, centers=list(range(1,33)),
                gold_policy='filter_unmatched_gt_v1',input_path_policy=paths.POLICY,
                audio_hash_verification='disabled_user_requested',cluster_unit='canonical_audio_path',
                numeric_control_policy='diagnostic_only_no_thresholds',
                physical_layers=32, hidden=960, query_heads=15, kv_heads=5,
                parameters='float32', forward='float32_no_autocast', tf32=False, seed=SEED,
                frontend=dict(common.BACKEND), audio_samples=480000, audio_tokens=50,
                prefix='SEP_audio50_SEP_text', text_offset=52, prompt_instruction=INSTRUCTION,
                normalization='native_lowercase_ASCII_then_exact_space_answer_colon_space',
                option_tokens='nonempty_original_slot_label_delimiter_body', audio_positions=list(range(1,51)),
                readout='last_valid_prompt_query_predicting_first_label_no_teacher_forcing',
                use_cache=False, generation=False, attention='sdpa_explicit_4d_additive_causal_all_heads',
                knockout='target_query_source_key_pre_softmax_negative_infinity',
                scoring='valid_bare_lowercase_single_label_renormalized', metric='ko_minus_baseline_probability_pp',
                cohort='mmar1000_filter_unmatched_gt_or_fixed_reasonaqa5000_only_two_mcq_subtypes_no_performance_screening')
