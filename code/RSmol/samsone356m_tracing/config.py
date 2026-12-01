"""Only the three original cohorts, with complete Samsone356M and 32 text layers."""
from pathlib import Path
from samsone_stage1 import common

ROOT, REMOTE = common.ROOT, common.REMOTE
PACKAGE = Path(__file__).resolve().parent
TEXT_ASSETS = PACKAGE/'assets/smollm2-360m'
SCHEMA = 'samsone356m_native_answer_letters_bf16_tracing_v1'
WORLD, SEED, LAYERS, HIDDEN, AUDIO = 8, 1234, 32, 960, 50
TASKS = tuple(('tracing',task) for task in ('mmar','mmau','reasonaqa'))
GROUPS = {'mmau': {'perception':331,'semantic':230,'reasoning':439},
          'mmar': {'Signal Layer':43,'Perception Layer':404,'Semantic Layer':412,'Cultural Layer':141}}
REASON_GROUPS = ('audiocaps_mcq','clotho_mcq','clotho_aqa_yesno')


def source(method,task):
    if (method,task) not in TASKS:
        raise ValueError('only Samsone356M tracing mmar/mmau/reasonaqa is supported')
    if task=='reasonaqa':
        return REMOTE/'data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json'
    return REMOTE/f'data/mizar_{task}1000_letters_eot_v1/manifest.json'


def rows(task):
    return 5000 if task=='reasonaqa' else 1000


def output_name(method,task):
    source(method,task)
    return f'samsone356m_tracing_{task}_native_bf16_32layers_8gpu3090_v1'


def protocol(method,task):
    source(method,task)
    return dict(schema=SCHEMA,method=method,task=task,world=WORLD,partition='pdgpu-3090',
                model='full_Samsone356M',text_layers=LAYERS,text_hidden_size=HIDDEN,
                parameters='bfloat16',forward='bfloat16_no_autocast',
                frontend='float32_SoundFile_torchaudio_16k_first30_right_zero_pad',
                prompt='native_lowercase_ASCII_then_exact_space_answer_colon_space',
                question_EOT=False,prompt_padding='native_compaction_no_fixed256_no_PAD17',
                prefix='learned_SEP_audio50_learned_SEP_dynamic_text',readout='last_valid_prefix_position',
                use_cache=False,generation=False,tf32=False,seed=SEED,
                scoring='bare_single_targets_full_pruned_vocab_FP32_log_softmax_then_FP64_exp',
                invalid_choices='null_keep_original_slots',tie='first_valid_original_slot',
                selection='first500_qualifying_in_fixed_shuffle' if task=='reasonaqa' else 'all_qualifying')
