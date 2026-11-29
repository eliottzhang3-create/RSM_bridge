"""Fixed experiments, native prompt, BF16 resident parameters, eight 3090 GPUs."""
from pathlib import Path
from samsone_stage1 import common

ROOT, REMOTE = common.ROOT, common.REMOTE
PACKAGE = Path(__file__).resolve().parent
SCHEMA = 'samsone_native_answer_letters_bf16_analysis_v1'
WORLD, SEED, LAYERS, HIDDEN, AUDIO = 8, 1234, 30, 576, 50
TASKS = (('cka','calibration'), ('ablation','mmau'), ('ablation','mmar'),
         ('triplet','mmau'), ('triplet','mmar'), ('tracing','reasonaqa'),
         ('tracing','mmau'), ('tracing','mmar'))
GROUPS = {'calibration': dict.fromkeys(('mmau','mmsu','mmar','reasonaqa'),25),
          'mmau': {'perception':331,'semantic':230,'reasoning':439},
          'mmar': {'Signal Layer':43,'Perception Layer':404,'Semantic Layer':412,'Cultural Layer':141}}
REASON_GROUPS = ('audiocaps_mcq','clotho_mcq','clotho_aqa_yesno')


def source(method, task):
    if (method,task) not in TASKS:
        raise ValueError('unsupported analysis method/dataset')
    if method == 'cka':
        return REMOTE/'data/mizar_prune_calibration100_seed1234_v1/manifest.json'
    if task == 'reasonaqa':
        return REMOTE/'data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json'
    return REMOTE/f'data/mizar_{task}1000_letters_eot_v1/manifest.json'


def rows(task):
    return 100 if task == 'calibration' else 5000 if task == 'reasonaqa' else 1000


def conditions(method):
    if method == 'ablation':
        return ((), *((i,) for i in range(2,30)))
    if method == 'triplet':
        return ((), *((i,i+1,i+2) for i in range(6,26)))
    raise ValueError('conditions are for ablation/triplet only')


def condition_name(dropped):
    return 'baseline' if not dropped else 'drop_'+'_'.join(f'{i:02d}' for i in dropped)


def output_name(method, task):
    return f'samsone_{method}_{task}_native_bf16_8gpu3090_v1'


def protocol(method, task):
    source(method,task)
    return dict(schema=SCHEMA, method=method, task=task, world=8, partition='pdgpu-3090',
                model='full_Samsone134M', parameters='bfloat16', forward='bfloat16_no_autocast',
                frontend='float32_SoundFile_torchaudio_16k_first30_right_zero_pad',
                prompt='native_lowercase_ASCII_then_exact_space_answer_colon_space',
                question_EOT=False, prompt_padding='native_compaction_no_fixed256_no_PAD17',
                prefix='learned_SEP_audio50_learned_SEP_dynamic_text', readout='last_valid_prefix_position',
                use_cache=False, generation=False, tf32=False, seed=1234,
                scoring='bare_single_targets_full_pruned_vocab_FP32_log_softmax_then_FP64_exp',
                invalid_choices='null_keep_original_slots', tie='first_valid_original_slot',
                selection='first500_qualifying_in_fixed_shuffle' if task=='reasonaqa' else
                          'all_qualifying' if method=='tracing' else 'original_frozen_full_cohort')
