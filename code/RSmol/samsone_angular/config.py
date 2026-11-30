"""Full frozen cohorts, original full checkpoint, and eight 5090 workers."""
from pathlib import Path
from samsone_stage1 import common
from samsone_analysis import config as original

ROOT, REMOTE = common.ROOT, common.REMOTE
PACKAGE = Path(__file__).resolve().parent
SCHEMA = 'samsone_last_token_angular_native_bf16_v1'
LAYERS, HIDDEN, WORLD, SEED = 30, 576, 8, 1234
TASKS = ('reasonaqa', 'mmau')


def rows(task):
    if task not in TASKS: raise ValueError('expected ReasonAQA5000 or MMAU1000')
    return 5000 if task == 'reasonaqa' else 1000


def name(task):
    rows(task)
    return f'samsone_angular_{task}{rows(task)}_native_bf16_8gpu5090_v1'


def source(task):
    rows(task)
    return REMOTE/f'data/samsone_tracing_{task}_native_bf16_8gpu3090_v1/manifest.json'


def protocol(task):
    value = dict(original.protocol('tracing', task))
    value.update(schema=SCHEMA, method='angular', partition='pdgpu-5090',
                 selection='all_original_frozen_questions_no_correctness_filter',
                 capture='last_valid_prefix_token_31_raw_boundaries_before_final_norm',
                 boundary_index='h0=input_L1; hb=raw_output_Lb; A_j=d(h[j-1],h[j])',
                 distance='FP64_arccos_clipped_cosine_div_pi_then_question_mean',
                 auxiliary='L2_norm_and_relative_residual_update;not_ETD_primary_metric',
                 silence=False, checkpoint_variant='original_full30_not_S2_recurrent')
    return value
