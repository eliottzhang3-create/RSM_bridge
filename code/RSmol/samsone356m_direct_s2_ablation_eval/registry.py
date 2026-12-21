"""Explicit immutable checkpoint/architecture registry; never group by step alone."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
NAMESPACE = 'samsone356m_direct_s2_ablation_eval_fp32_step4264_v1'
STEP = 4264
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256 = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS = ('write_pre','read_pre','write_0','read_0','write_1','read_final')
MESH_TRACE = tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32))
MODELS = {
    'mesh4': dict(package='samsone356m_mesh_l14_28x2_4slot_stage2_from_released',
        route='samsone356m_mesh_l14_28x2_4slot_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261221_012105028756160',schema=464,stage='MESH_L2_B4_DIRECT_S2',
        slots=4,kind='mesh',schedule=MESH_TRACE,routers=ROUTERS,added_parameters=23064),
    'mesh6': dict(package='samsone356m_mesh_l14_28x2_6slot_stage2_from_released',
        route='samsone356m_mesh_l14_28x2_6slot_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261221_012114164916815',schema=465,stage='MESH_L2_B6_DIRECT_S2',
        slots=6,kind='mesh',schedule=MESH_TRACE,routers=ROUTERS,added_parameters=34596),
    'nonloop': dict(package='samsone356m_nonloop_stage2_from_released',
        route='samsone356m_nonloop_stage2_from_released_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261221_012053510351756',schema=467,stage='NONLOOP_STAGE2_FROM_RELEASED',
        slots=0,kind='native',schedule=tuple(range(32)),routers=(),added_parameters=0),
}
BENCHMARK = 'mmau_pro_mcq'
ROWS = dict(mmau=1000,mmar=1000,mmau_pro_mcq=4592,adqa=3000)
SOURCE_ROWS,EXCLUDED_ROWS,UNIQUE_AUDIO = 5305,713,5039
EXPECTED_SEAL = 'ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS = {f'{model}-{task}':(model,task) for model in MODELS for task in ROWS}


def checkpoint(model):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    if benchmark not in ROWS:
        raise ValueError('unknown benchmark')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
