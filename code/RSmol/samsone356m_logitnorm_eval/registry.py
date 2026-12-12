"""Exact schema101 final checkpoint; two full benchmarks, independent outputs."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
KEY = 'multipass_option_logitnorm_r3p5195'
STEP = 12789
RUN = 'formal_20261212_151349137648162'
NAMESPACE = 'samsone356m_logitnorm_eval_fp32_step12789_v1'
SCHEDULE = tuple(range(13)) + tuple(range(13, 25))*3 + tuple(range(25, 32))
MODELS = {KEY: dict(
    route='samsone356m_s2_multipass_option_logitnorm_r3p5195_fp32_3epochs_gbs64_v1',
    run=RUN, schema=101, package='samsone356m_s2_multipass_option_logitnorm',
    core=tuple(range(13, 25)), schedule=SCHEDULE)}
ROWS = dict(mmau=1000, mmar=1000)
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint():
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{STEP}'/benchmark
