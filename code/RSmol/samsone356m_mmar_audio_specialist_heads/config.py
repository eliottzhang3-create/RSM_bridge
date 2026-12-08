"""Immutable extraction protocol; statistical options do not change raw observations."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT, REMOTE = common.ROOT, common.REMOTE
NAME = 'samsone356m_mmar_audio_specialist_heads'
NAMESPACE = NAME + '_bf16_1gpu3090_v1'
LAYERS, HEADS, KV_HEADS, OFFSET, SEED = 32, 15, 5, 52, 1234
GROUPS = {'Signal Layer': 43, 'Perception Layer': 404,
          'Semantic Layer': 412, 'Cultural Layer': 141}


def canonical(value):
    text = str(value)
    alias = '/mnt/cloudstorfs/sjtu_home/jinwei.zhang'
    if text == alias or text.startswith(alias + '/'):
        return str(REMOTE) + text[len(alias):]
    return text


def protocol():
    return dict(schema=NAME + '_v1', model='released_Samsone356M', layers=LAYERS,
                query_heads=HEADS, kv_heads=KV_HEADS, parameters='bfloat16',
                forward='bfloat16_no_autocast', observation='float32_QK_softmax',
                attention_backend='native_sdpa_2d_input_mask_no_rewrite',
                tf32=False, seed=SEED, batch_size=1, workers=1, use_cache=False,
                prompt='original_question_original_slot_options_native_normalize_then_space_answer_colon_space',
                extra_instruction=None, audio_tokens=50, audio_positions=list(range(1, 51)),
                text_offset=OFFSET, readout='last_prompt_token_before_generation',
                label='valid_bare_lowercase_single_token_argmax_original_slots',
                frontend=dict(common.BACKEND), audio_samples=480000,
                silence='zero_processed_waveform_keep_per_item_mask_then_same_frontend_encoder_projector',
                gold_policy='filter_unmatched_gt_v1', audio_hash_verification='disabled',
                split='canonical_audio_path_grouped_category_balanced_60_40_seed1234_v1',
                head_selection='global_topk_abs_Pearson_audio_mass_vs_correctness_calibration_only')
