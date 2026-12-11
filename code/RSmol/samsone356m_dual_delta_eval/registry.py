"""Exact v2/schema12 final checkpoint and independent stage execution order."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
KEY='l10_18x2_l20_28x2_delta_v2'
STEP=8526
RUN='formal_20261210_205029166359991'
NAMESPACE='samsone356m_dual_delta_eval_fp32_step8526_v2'
BLOCK_SCHEDULE=(tuple((i,'primary',0) for i in range(18))
    +tuple((i,'stage1_loop',52) for i in range(9,18))
    +tuple((i,'primary',0) for i in range(18,28))
    +tuple((i,'stage2_loop','options') for i in range(19,28))
    +tuple((i,'primary',0) for i in range(28,32)))
SCHEDULE=tuple(i for i,_,_ in BLOCK_SCHEDULE)
MODELS={KEY:dict(route='samsone356m_s2_l10_18x2_l20_28x2_delta_fp32_2epochs_gbs64_v2',
    run=RUN,schema=12,package='samsone356m_s2_l10_18x2_l20_28x2_delta',schedule=SCHEDULE)}
ROWS=dict(mmau=1000,mmar=1000,adqa=3000)
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint():
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{STEP}'/benchmark
