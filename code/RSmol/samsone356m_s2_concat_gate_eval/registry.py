"""One exact training run, two full benchmarks; never search for latest."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
STEP = 12789
NAMESPACE = 'samsone356m_s2_concat_gate_eval_fp32_step12789_v1'
MODELS = {
    'l14_25x3_concat_gate': dict(
        route='samsone356m_s2_l14_25x3_concat_gate_frozen_embed_fp32_3epochs_gbs64_v1',
        run='formal_20261204_162009193873395', schema=2,
        package='samsone356m_s2_l14_25x3_concat_gate', core=tuple(range(13, 25)),
        schedule=tuple(range(13)) + tuple(range(13, 25))*3 + tuple(range(25, 32))),
}


def checkpoint(model):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    root = Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE
    return root/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
