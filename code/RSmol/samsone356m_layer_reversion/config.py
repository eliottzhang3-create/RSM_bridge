"""Dependency-light experiment definition. Layer numbers in reports are one-based."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_eval.arguments import protocol as native_protocol
from samsone356m_s2_eval.registry import checkpoint

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
WORLD = 4
LAYERS = 32
ROWS = 1000
NAMESPACE = 'samsone356m_full_s2_layer_reversion_mmar_fp32_step12789_v2'
CHECKPOINT = checkpoint('full')
INITIAL = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
BLOCK_PREFIX = 'text_model.model.model.layers.'


def conditions(target):
    if target not in ('4', '8', 'all'):
        raise ValueError('target must be 4, 8 or all')
    result = [dict(id='baseline', width=0, start=None, end=None, layers=[])]
    for width in ((4, 8) if target == 'all' else (int(target),)):
        for start in range(1, LAYERS-width+2):
            end = start+width-1
            result.append(dict(id=f'w{width}_L{start:02d}_{end:02d}', width=width,
                               start=start, end=end, layers=list(range(start, end+1))))
    return result


def protocol():
    return dict(native_protocol('float32'), experiment='physical_decoder_window_restore_released_weights_v1',
                model_route='full', physical_layers=32, logical_layers=32, cache_slots=32,
                window_stride=1, donor_conversion='original_loaded_values_to_float32',
                replace='all_state_of_selected_decoder_blocks_including_both_block_norms',
                preserve='trained_projector_other_blocks_final_norm_and_all_nonblock_state',
                conditions_independent=True, primary_metric='official_MMAR_raw_generated_text_accuracy')
