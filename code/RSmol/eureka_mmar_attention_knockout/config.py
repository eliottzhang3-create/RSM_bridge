"""Original Eureka Instruct, MMAR, two attention paths, one 3090."""
from pathlib import Path
from eureka_audio.common import ROOT, REMOTE

PACKAGE = Path(__file__).resolve().parent
WORLD, LAYERS, HEADS, KV_HEADS, SEED = 1, 28, 16, 8, 1234
PATHS = ('audio_to_options', 'options_to_answer')
INSTRUCTION = 'Reply only with the correct option letter.'
MMAR_GROUPS = {'Signal Layer':43, 'Perception Layer':404, 'Semantic Layer':412, 'Cultural Layer':141}
SCHEMA = 'eureka_mmar_attention_knockout_inputs_v1'


def namespace(width=9):
    if width != 9: raise ValueError('this route fixes k=9')
    return 'eureka_instruct_mmar_attention_knockout_bf16_k9_1gpu3090_v1'


def conditions(width=9):
    namespace(width)
    values = [dict(id='baseline', path='baseline', center=None, start=None, end=None, layers=[])]
    for path in PATHS:
        for center in range(1, LAYERS+1):
            start, end = max(1, center-4), min(LAYERS, center+4)
            values.append(dict(id=f'{path}_L{center:02d}', path=path, center=center,
                               start=start, end=end, layers=list(range(start, end+1))))
    return values


def protocol(width=9):
    namespace(width)
    return dict(schema='eureka_mmar_attention_knockout_v1', width=width, centers=list(range(1,29)),
        model='published_Eureka_Audio_Instruct', workers=1, physical_layers=28, hidden=2048,
        query_heads=16, kv_heads=8, parameters='bfloat16', forward='native_BF16_SDPA_autocast',
        tf32=False, seed=SEED, use_cache=False, generation=False, training=False,
        audio='SoundFile_FP32_native_mono_16k_pad1280_mel128_chunk3000_full_recording',
        audio_positions='token_type_ids==3; exclude audio_start/end',
        audio_hash_verification='disabled; no source/waveform/mel content hashes',
        input_path_policy='remote_home_aliases_v1', gold_policy='filter_unmatched_gt_v1',
        prompt_instruction=INSTRUCTION, prompt='original_case_order_slots_native_audio_first_chat_thinking_false',
        option_tokens='nonempty_original_slot_label_delimiter_body_full_after_audio_BPE_offsets',
        readout='last_native_generation_prefix_token_after_empty_think_predicting_first_label',
        attention='SDPA_explicit_4D_additive_causal_all_heads_same_baseline_KO_shape',
        knockout='target_query_source_key_pre_softmax_negative_infinity',
        numeric_control_policy='diagnostic_only_no_thresholds',
        scoring='valid_bare_lowercase_single_label_renormalized_full151936_auxiliary',
        metric='ko_minus_baseline_probability_pp', cluster_unit='canonical_audio_path')
