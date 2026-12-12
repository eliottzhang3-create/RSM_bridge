"""Exact run, two registered snapshots, four requested evaluations only."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
KEY='multipass_option_logitnorm_r3p5195'
RUN='formal_20261212_151349137648162'
TOTAL_STEPS=12789
STEPS={12789:dict(cursor=(3,0)),8526:dict(cursor=(2,0))}
NAMESPACE='samsone356m_logitnorm_multistep_eval_fp32_v1'
SCHEDULE=tuple(range(13))+tuple(range(13,25))*3+tuple(range(25,32))
MODELS={KEY:dict(route='samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1',
    run=RUN,schema=101,package='samsone356m_s2_multipass_option_logitnorm',
    core=tuple(range(13,25)),schedule=SCHEDULE)}
TARGETS={
    'step12789_adqa':(12789,'adqa'),
    'step8526_mmau':(8526,'mmau'),
    'step8526_mmar':(8526,'mmar'),
    'step8526_adqa':(8526,'adqa'),
}
ROWS=dict(mmau=1000,mmar=1000,adqa=3000)
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint(step):
    if step not in STEPS:raise ValueError('unregistered checkpoint step')
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{step}.ckpt'


def output(step,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{step}'/benchmark
