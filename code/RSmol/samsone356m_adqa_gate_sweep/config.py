"""Fixed scientific scope and portable, complete source identity."""
import hashlib
from pathlib import Path
from samsone_stage1 import common
from samsone356m_loop_adqa_mmar_analysis import config as previous
from samsone356m_loop_adqa_mmar_analysis.reuse import serialized_config

PACKAGE = Path(__file__).resolve().parent
NAMESPACE = 'samsone356m_adqa_gate_sweep_fp32_step12789_v1'
ROWS = 3000
PROTOCOLS = ('native', 'letter')
CONDITIONS = ('zero', 'half_learned', 'learned', 'half_to_one', 'one')
FORMULAS = ('0', '0.5G3', 'G3', 'G3+0.5(1-G3)', '1')
BINDINGS = previous.BINDINGS
canonical = previous.canonical
checkpoint = lambda: previous.checkpoint('loop')


def protocol():
    return dict(schema='adqa_third_gate_five_real_codas_v1', dataset='adqa', rows=ROWS,
        model='l14_25x3_concat_gate', checkpoint=canonical(checkpoint()),
        conditions=dict(zip(CONDITIONS, FORMULAS)), gate='elementwise_batch_sequence_channel',
        intervention='third_pass_only_all_valid_tokens_including_SEPs', first_two_gates='unchanged',
        shared_anchors='same_H2_C3_original_G3_within_each_question_and_prompt',
        learned='reuse_actual_original_gate_fused_H3', endpoints='zero_exact_H2_one_exact_C3',
        readout='full_sequence_L26_to_L32_final_RMSNorm_actual_pruned_lm_head_last_prompt',
        prompts=dict(native='unchanged', letter=previous.INSTRUCTION), frontend=common.protocol(),
        generation=False, direct_lens=False, per_layer_observation=False, cache=False,
        dtype='float32', autocast=False, tf32=False, seed=1234, batch_size=1,
        audio='one_public_encoder_call_per_question_reused_between_prompts; no_audio_hash',
        labels='all_original_slots_including_empty; set_aware_duplicate_gold',
        nll='conditional_gold_group_logsumexp_all_labels_minus_logsumexp_gold_labels',
        statistics='question_paired_10000_seed1234_pointwise_95CI_deltas_vs_learned',
        numerical_controls='first_12_original_rows; diagnostics_only; top1_disagreement_REVIEW_REQUIRED')


def source_files():
    files = set(previous.source_files())
    files.update(previous.PACKAGE.glob('*.py'))
    files.update(PACKAGE.glob('*.py'))
    files.update((PACKAGE/'run.sh', common.ROOT/'run_samsone356m_adqa_gate_sweep_3090.sh'))
    return sorted(files)


def text_digest(content):
    # Windows checkout CRLF and Linux checkout LF represent the same source.
    return hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest()


def source_inventory():
    return {p.relative_to(common.ROOT).as_posix():text_digest(p.read_bytes()) for p in source_files()}


def source_identity():
    return common.sha(source_inventory())


def model_assets(audit):
    return common.sha(serialized_config({k:audit.get(k) for k in
        ('tokenizer', 'text_config', 'whisper_config', 'feature_extractor_config')}))
