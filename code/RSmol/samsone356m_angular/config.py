"""Full ReasonAQA5000, complete released Samsone356M, four 3090 workers."""
from pathlib import Path
from samsone_stage1 import common
from . import native_config

ROOT, REMOTE = common.ROOT, common.REMOTE
PACKAGE = Path(__file__).resolve().parent
TEXT_ASSETS = PACKAGE/'assets/smollm2-360m'
SCHEMA = 'samsone356m_last_token_angular_native_bf16_v1'
LAYERS, HIDDEN, WORLD, SEED = 32, 960, 4, 1234
BOUNDARIES, MAX_SPAN = LAYERS+1, LAYERS//2
TASKS = ('reasonaqa',)


def rows(task):
    if task not in TASKS: raise ValueError('this experiment requires full ReasonAQA5000')
    return 5000


def name(task):
    return f'samsone356m_angular_{task}{rows(task)}_native_bf16_4gpu3090_v1'


def source(task):
    rows(task)
    return REMOTE/f'data/samsone356m_tracing_{task}_native_bf16_32layers_4gpu3090_v1/manifest.json'


def protocol(task):
    rows(task)
    value = dict(native_config.protocol('tracing', task))
    value.update(schema=SCHEMA, method='angular',
                 selection='all_original_frozen_questions_no_correctness_filter',
                 capture='last_valid_prefix_token_33_raw_boundaries_before_final_norm',
                 boundary_index='h0=input_L1; hb=raw_output_Lb; A_j=d(h[j-1],h[j])',
                 distance='FP64_arccos_clipped_cosine_div_pi_then_question_mean',
                 max_span=MAX_SPAN,
                 auxiliary='L2_norm_and_relative_residual_update;not_ETD_primary_metric',
                 silence=False, checkpoint_variant='original_full32_Samsone356M')
    return value
