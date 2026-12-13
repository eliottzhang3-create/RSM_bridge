"""Production experiment identities; no ML imports needed for argument preview."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = '/hpc_stor03/sjtu_home/jinwei.zhang'
UPDATES, INTERVAL, SOURCE_STEP = 1000, 25, 12789
RELEASED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
EXPERIMENTS = {
    'full32': dict(parent='samsone356m_s2_full_finetune',
        package='samsone356m_s2_full_option_norm_diagnostic',
        source_route='samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1',
        source_run='formal_20261203_171653358432114', exits=1),
    'loop_ce': dict(parent='samsone356m_s2_l14_25x3_concat_gate',
        package='samsone356m_s2_loop_ce_option_norm_diagnostic',
        source_route='samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1',
        source_run='formal_20261204_162009193873395', exits=3),
    'loop_logitnorm': dict(parent='samsone356m_s2_multipass_option_logitnorm',
        package='samsone356m_s2_loop_logitnorm_option_norm_diagnostic',
        source_route='samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1',
        source_run='formal_20261212_151349137648162', exits=3),
}
for key, entry in EXPERIMENTS.items():
    entry['source_checkpoint'] = (BASE + '/outputs/RSmol/' + entry['source_route'] + '/'
        + entry['source_run'] + '/formal/checkpoints/model--step-12789.ckpt')
    entry['route'] = 'samsone356m_option_norm_' + key + '_from12789_1000updates_fp32_gbs64_v1'


def execution(key):
    return dict(kind='option_norm_diagnostic', experiment=key, updates=UPDATES,
        interval=INTERVAL, source_step=SOURCE_STEP, save_checkpoints=False,
        restore_optimizer=False, restore_scheduler=False, restore_rng=False,
        lr_horizon='original_three_epoch_schedule_restarted_at_local_step_zero',
        sampling='same_seed1234_epoch0_order_current_update_only',
        readout='first_answer_letter_predictor_valid_option_logits_before_normalization')


def code_identity():
    from mizar_s3_data_prepare.io_utils import digest
    paths = [ROOT / 'run_samsone356m_option_norm_diagnostic_8gpu_3090.sh']
    for folder in [PACKAGE, *(ROOT / e['package'] for e in EXPERIMENTS.values())]:
        paths += [p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py', '.sh', '.json')]
    for folder in ('samsone_stage1', 'samsone_s2_data_prepare', 'mizar_s3_data_prepare'):
        paths += [p for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix in ('.py', '.json')]
    paths += [ROOT / 'scripts/audit_mizar_s1_raw_audio.py']
    return digest({p.relative_to(ROOT).as_posix(): digest(p.read_bytes().replace(b'\r\n', b'\n').hex())
                   for p in sorted(set(paths))})
