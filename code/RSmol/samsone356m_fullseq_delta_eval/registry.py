"""Exact completed schema9 checkpoint and full-sequence execution order."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
KEY = 'fullseq_delta_reentry_sigmoid0'
STEP = 8526
RUN = 'formal_20261208_201900316703989'
NAMESPACE = 'samsone356m_fullseq_delta_eval_fp32_step8526_v1'
SCHEDULE = tuple(range(17)) + tuple(range(17, 28))*3 + tuple(range(28, 32))
BANK_SCHEDULE = (tuple((i, 'primary') for i in range(28))
    + tuple((i, f'loop_t{t}') for t in (2, 3) for i in range(17, 28))
    + tuple((i, 'primary') for i in range(28, 32)))
MODELS = {KEY: dict(route='samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1',
    run=RUN, schema=9, package='samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0', schedule=SCHEDULE)}
ROWS = dict(mmau=1000, mmar=1000, adqa=3000)
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint():
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{STEP}'/benchmark
