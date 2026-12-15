"""One pinned Orthograd diagnostic; historical three-run identities stay unchanged."""
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=Path(__file__).resolve().parent
BASE='/hpc_stor03/sjtu_home/jinwei.zhang'
UPDATES, INTERVAL, SOURCE_STEP=1000,25,12789
RELEASED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
EXPERIMENTS={
    'loop_orthograd':dict(package=PACKAGE.name,parent='samsone356m_s2_twopass_option_orthograd',exits=2,
        source_route='samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1',
        source_run='formal_20261214_132552594086383',
        source_checkpoint=BASE+'/outputs/RSmol/samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1/'
            'formal_20261214_132552594086383/formal/checkpoints/model--step-12789.ckpt')}


def execution(key):
    if key not in EXPERIMENTS:
        raise ValueError('only the isolated loop_orthograd experiment is supported')
    return dict(kind='option_norm_diagnostic',experiment=key,updates=UPDATES,
        interval=INTERVAL,source_step=SOURCE_STEP,save_checkpoints=False,
        restore_optimizer=False,restore_scheduler=False,restore_rng=False,
        lr_horizon='original_three_epoch_schedule_restarted_at_local_step_zero',
        sampling='same_seed1234_epoch0_order_current_update_only',
        readout='first_answer_letter_predictor_valid_option_logits_before_normalization')


def code_identity():
    from mizar_s3_data_prepare.io_utils import digest
    paths=[ROOT/'run_samsone356m_twopass_option_orthograd_diagnostic_8gpu_3090.sh']
    for folder in (PACKAGE,ROOT/'samsone_stage1',ROOT/'samsone_s2_data_prepare',ROOT/'mizar_s3_data_prepare'):
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py','.sh','.json'))
    paths.append(ROOT/'scripts/audit_mizar_s1_raw_audio.py')
    return digest({p.relative_to(ROOT).as_posix():digest(p.read_bytes().replace(b'\r\n',b'\n').hex())
        for p in sorted(set(paths))})
