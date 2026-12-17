"""One exact schema42 SPRI final snapshot and three complete benchmarks."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
KEY = 'spri4_l6_25_full_cot'
RUN = 'formal_20261217_012050081194372'
ROUTE = 'samsone134m_spri4_l6_25_full_cot_fp32_1epoch_gbs128_lb0p01_v2'
TOTAL_STEPS = 11543
STEPS = {11543: dict(cursor=(1, 0))}
TARGETS = {name: (11543, name) for name in ('mmau', 'mmar', 'adqa')}
ROWS = dict(mmau=1000, mmar=1000, adqa=3000)
RELEASED = common.REMOTE/'models/Samsone/samsone_134m_model_bf16.ckpt'
NAMESPACE = 'samsone134m_spri_stage1_eval_fp32_step11543_v1'


def checkpoint(step):
    if step not in STEPS:
        raise ValueError('unregistered checkpoint step')
    return common.REMOTE/'outputs/RSmol'/ROUTE/RUN/f'formal/checkpoints/model--step-{step}.ckpt'


def output(step, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{step}'/benchmark
