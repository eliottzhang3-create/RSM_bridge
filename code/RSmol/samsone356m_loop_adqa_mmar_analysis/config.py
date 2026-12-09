"""Frozen experiment identity; no layer-wise logit lens or hidden-state sweep."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_attention_knockout.paths import canonical

PACKAGE = Path(__file__).resolve().parent
NAMESPACE = 'samsone356m_loop_adqa_mmar_analysis_fp32_step12789_v1'
ROWS = {'adqa': 3000, 'mmar': 1000}
MODELS = {
    'loop': dict(backend='samsone356m_s2_concat_gate_eval.runtime', key='l14_25x3_concat_gate', schema=2,
        route='samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1',
        run='formal_20261204_162009193873395', blocks=56),
    'full': dict(backend='samsone356m_s2_eval.runtime', key='full', schema=1,
        route='samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1',
        run='formal_20261203_171653358432114', blocks=32),
}
INSTRUCTION = 'Reply only with the correct option letter.'
PROTOCOLS = ('native', 'letter')
BINDINGS = ('source', 'catalog', 'prompts', 'checkpoint', 'assets', 'model_assets')


def checkpoint(model):
    s = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/'formal/checkpoints/model--step-12789.ckpt'


def native_source(model, dataset):
    if dataset == 'adqa':
        if model == 'loop':
            return None
        namespace, key = 'samsone356m_adqa_eval_fp32_v1', 'full'
    else:
        namespace = ('samsone356m_s2_concat_gate_eval_fp32_step12789_v1' if model == 'loop'
                     else 'samsone356m_s2_eval_fp32_step12789_v1')
        key = MODELS[model]['key']
    return common.REMOTE/'outputs/RSmol'/namespace/key/MODELS[model]['run']/'step-12789'/dataset


def protocol():
    frontend=dict(common.protocol(),model='Samsone356M')
    return dict(schema='loop_boundary_real_coda_v1', models={k:dict(v) for k,v in MODELS.items()},
        seed=1234, dtype='float32', autocast=False, tf32=False, batch_size=1,
        frontend=frontend, prompts=dict(native='unchanged', letter=INSTRUCTION),
        state_observation='H0_C1_H1_C2_H2_C3_H3_only; full_H13_H25_H32',
        readouts='full_sequence_L26_to_L32_then_actual_final_norm_head_at_last_prompt',
        no_layerwise_logits=True, no_direct_lens=True, analysis_cache=False,
        native_generation='original_HF_greedy_cache_beam1_max100_EOS0',
        letter_top1='forced_choice_all_original_slots_including_empty',
        audio_hash_verification='disabled; relative_paths_only', bootstrap=10000,
        numeric_controls='record_differences_no_numeric_thresholds')


def source_files():
    # Use the established delivery inventories for the strict loaders and vendor.
    repo = common.ROOT.parents[1]
    files = set(PACKAGE.glob('*.py')) | {PACKAGE/'run.sh', common.ROOT/'run_samsone356m_loop_adqa_mmar_analysis_3090.sh'}
    for name in ('samsone356m_s2_concat_gate_eval', 'samsone356m_adqa_eval'):
        for line in (common.ROOT/name/'sync_files.txt').read_text(encoding='utf-8').splitlines():
            p = repo/line
            if line.startswith('code/') and p.suffix in ('.py', '.json', '.sh') and p.is_file():
                files.add(p)
    files.add(common.ROOT/'samsone356m_attention_knockout/paths.py')
    return sorted(files)


def source_identity():
    return common.sha({p.relative_to(common.ROOT).as_posix():common.file_sha(p) for p in source_files()})


def model_assets(audit):
    return common.sha({k:audit.get(k) for k in ('tokenizer','text_config','whisper_config','feature_extractor_config')})
