"""Fixed cohorts and single-node four-5090 analysis protocol."""
from pathlib import Path
from eureka_audio.common import ROOT, REMOTE

PACKAGE = Path(__file__).resolve().parent
WORLD, SEED, LAYERS, HIDDEN, VOCAB = 4, 1234, 28, 2048, 151936
SCHEMA = 'eureka_instruct_native_analysis_bf16_sdpa_28layers_v1'
GROUPS = {'mmau': {'perception':331, 'semantic':230, 'reasoning':439},
          'mmar': {'Signal Layer':43, 'Perception Layer':404, 'Semantic Layer':412, 'Cultural Layer':141}}
REASON_GROUPS = ('audiocaps_mcq', 'clotho_mcq', 'clotho_aqa_yesno')
MCQ_CUE = 'Answer with only the lowercase option letter.'
YESNO_CUE = 'Answer with only yes or no.'

def rows(task):
    if task not in ('mmau', 'mmar', 'reasonaqa'): raise ValueError('unknown cohort')
    return 5000 if task == 'reasonaqa' else 1000

def source(task):
    rows(task)
    return REMOTE/('data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json'
                   if task == 'reasonaqa' else f'data/mizar_{task}1000_letters_eot_v1/manifest.json')

def input_name(task):
    return f'eureka_instruct_analysis_{task}{rows(task)}_native_bf16_sdpa_28layers_4gpu5090_v1'

def output_name(method, task):
    rows(task)
    return f'eureka_instruct_{method}_{task}_native_bf16_sdpa_28layers_4gpu5090_v2'

def input_protocol(task):
    return dict(schema=SCHEMA, task=task, n=rows(task), model='Eureka-Audio-Instruct',
        prompt='original_case_question_ordered_lowercase_option_labels_native_chat_enable_thinking_false',
        mcq_instruction=MCQ_CUE, yesno_instruction=YESNO_CUE,
        audio='SoundFile_FP32_native_mono_resample16k_pad1280_mel_chunk3000_full_recording',
        candidates='context_verified_single_ordinary_token_full151936_FP32_logsoftmax_FP64_exp',
        invalid_choices='null_original_slots', unmapped_gold='retained_count_incorrect',
        seed=SEED, tie='first_valid_original_slot')

def protocol(method, task):
    if method not in ('tracing', 'angular') or method == 'angular' and task != 'reasonaqa':
        raise ValueError('unsupported analysis task')
    return dict(input_protocol(task), method=method, world=WORLD, partition='pdgpu-5090',
        text_layers=LAYERS, hidden_size=HIDDEN, dtype='bfloat16', attention='sdpa_whisper_and_qwen3',
        precision_context='same_as_eureka_audio.runtime.autocast', tf32=False, use_cache=False,
        attention_mask='explicit_all_valid_2D_same_causal_dispatch_v2',
        generation=False, selection=('all_original5000' if method == 'angular' else
        'first500_in_fixed_shuffle' if task == 'reasonaqa' else 'all_qualifying'),
        corruption='same_source_rate_channels_samples_zero_wave_through_native_Whisper_MoE',
        text_positions='all_valid_token_type_not3_including_chat_and_audio_boundaries',
        patch='independent_raw_postblock_all_text_full28_forward' if method == 'tracing' else None,
        capture='raw_h0_through_h28_last_valid_input_before_final_norm' if method == 'angular' else 'raw_postblock_text_states')
