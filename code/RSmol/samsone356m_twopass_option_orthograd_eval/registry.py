"""Exact schema104 two-pass Orthograd final snapshot and three full benchmarks."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
KEY='twopass_option_orthograd'
RUN='formal_20261214_132552594086383'
TOTAL_STEPS=12789
STEPS={12789:dict(cursor=(3,0))}
NAMESPACE='samsone356m_twopass_option_orthograd_eval_fp32_v1'
SCHEDULE=tuple(range(13))+tuple(range(13,25))*2+tuple(range(25,32))
MODELS={KEY:dict(route='samsone356m_s2_twopass_option_orthograd_fp32_3epochs_gbs64_v1',
    run=RUN,schema=104,package='samsone356m_s2_twopass_option_orthograd',
    core=tuple(range(13,25)),schedule=SCHEDULE)}
TARGETS={
    'mmau':(12789,'mmau'),
    'mmar':(12789,'mmar'),
    'adqa':(12789,'adqa'),
}
ROWS=dict(mmau=1000,mmar=1000,adqa=3000)
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint(step):
    if step not in STEPS:raise ValueError('unregistered checkpoint step')
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{step}.ckpt'


def output(step,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{step}'/benchmark
