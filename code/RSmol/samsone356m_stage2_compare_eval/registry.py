"""Explicit immutable run selection; two models may have the same step number."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
STEP = 4264
NAMESPACE = 'samsone356m_stage2_compare_eval_fp32_step4264_v1'
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
MODELS = {
    'mesh': dict(route='samsone356m_mesh_l14_28x2_stage2_5slot_fp32_2epochs_gbs128_v1',
                 run='formal_20261218_235533710792184', schema=454, stage='MESH_STAGE2',
                 package='samsone356m_mesh_l14_28x2_stage2',
                 schedule=tuple(range(13))+tuple(range(13, 28))*2+tuple(range(28, 32))),
    'baseline': dict(route='samsone356m_nonloop_stage2_fp32_2epochs_gbs128_v1',
                     run='formal_20261219_185111308657375', schema=455, stage='NONLOOP_STAGE2',
                     package='samsone356m_nonloop_baseline_stage2', schedule=tuple(range(32))),
}
ROWS = dict(mmar=1000, mmau=1000, adqa=3000)
TARGETS = {f'{model}-{task}': (model, task) for model in MODELS for task in ROWS}


def checkpoint(model):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
