"""Exact original MeSH451 / native452 Stage1 final23086 snapshots."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
STEP = 23086
NAMESPACE = 'samsone356m_stage1_compare_eval_fp32_step23086_v1'
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
MODELS = {
    'mesh': dict(route='samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1',
                 run='formal_20261217_231654850910990', schema=451, stage='MESH',
                 package='samsone356m_mesh_l14_28x2',
                 schedule=tuple(range(13))+tuple(range(13, 28))*2+tuple(range(28, 32))),
    'baseline': dict(route='samsone356m_nonloop_full_cot_fp32_2epochs_gbs128_v1',
                     run='formal_20261218_125241320883722', schema=452, stage='NONLOOP',
                     package='samsone356m_nonloop_baseline', schedule=tuple(range(32))),
}
ROWS = dict(mmar=1000, mmau=1000, adqa=3000)
TARGETS = {f'{model}-{task}': (model, task) for model in MODELS for task in ROWS}


def checkpoint(model):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
