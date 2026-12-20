"""One exact published-weight-direct-S2 final4264 checkpoint; no latest discovery."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
KEY = 'mesh'
STEP = 4264
NAMESPACE = 'samsone356m_mesh_stage2_from_released_eval_fp32_step4264_v1'
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
MODELS = {
    KEY: dict(route='samsone356m_mesh_l14_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1',
              run='formal_20261220_183725605510456', schema=457, stage='MESH_STAGE2_FROM_RELEASED',
              package='samsone356m_mesh_l14_28x2_stage2_from_released',
              schedule=tuple(range(13))+tuple(range(13, 28))*2+tuple(range(28, 32))),
}
ROWS = dict(mmar=1000, mmau=1000, adqa=3000)
TARGETS = {task: (KEY, task) for task in ROWS}


def checkpoint(model=KEY):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
