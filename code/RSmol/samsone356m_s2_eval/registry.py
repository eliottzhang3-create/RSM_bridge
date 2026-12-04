"""Exact S2 runs, never infer an architecture from a filename or latest file."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
STEP = 12789
NAMESPACE = 'samsone356m_s2_eval_fp32_step12789_v1'
MODELS = {
    'full': dict(route='samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1',
                 run='formal_20261203_171653358432114', schema=1,
                 package='samsone356m_s2_full_finetune', schedule=tuple(range(32))),
    'l14_25x3_frozen_adapter': dict(
        route='samsone356m_s2_l14_25x3_frozen_adapter_fp32_3epochs_gbs64_v1',
        run='formal_20261204_160943771896231', schema=3,
        package='samsone356m_s2_l14_25x3_frozen_adapter',
        schedule=tuple(range(13)) + tuple(range(13, 25))*3 + tuple(range(25, 32))),
}


def checkpoint(model):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    root = Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE
    return root/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
