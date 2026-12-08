"""Two exact user-selected final checkpoints; no latest-file discovery."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
STEP = 8526
NAMESPACE = 'samsone356m_suffix_kv_eval_fp32_step8526_v1'
SCHEDULE = tuple(range(17)) + tuple(range(17, 28))*3 + tuple(range(28, 32))
MODELS = {
    'delta_reentry_sigmoid0': dict(
        route='samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1',
        run='formal_20261207_225158600335252', schema=6,
        package='samsone356m_s2_l18_28x3_delta_reentry_sigmoid0', delta=True, schedule=SCHEDULE),
    'suffix_kv_lora': dict(
        route='samsone356m_s2_l18_28x3_suffix_kv_lora_fp32_2epochs_gbs64_v1',
        run='formal_20261207_153305552219468', schema=5,
        package='samsone356m_s2_l18_28x3_suffix_kv_lora', delta=False, schedule=SCHEDULE),
}


def checkpoint(model):
    s = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
