"""Exact completed schema8 run and layer-local attention/cache execution order."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
KEY = 'layer_attn2_suffix_kv_gate_m2'
STEP = 8526
RUN = 'formal_20261208_194635847672569'
NAMESPACE = 'samsone356m_layer_attn2_eval_fp32_step8526_v1'
SELECTED = (9, 12, 13, 14, 16, 17, 18, *range(21, 31))
ATTENTION_SCHEDULE = tuple((i, bank) for i in range(32)
    for bank in (('primary', 'attn_t2') if i in SELECTED else ('primary',)))
SCHEDULE = tuple(range(32))
MODELS = {KEY: dict(route='samsone356m_s2_layer_attn2_suffix_kv_gate_m2_fp32_2epochs_gbs64_v1',
    run=RUN, schema=8, package='samsone356m_s2_layer_attn2_suffix_kv_gate_m2', schedule=SCHEDULE)}
ROWS = dict(mmau=1000, mmar=1000, adqa=3000)
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint():
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{STEP}'/benchmark
