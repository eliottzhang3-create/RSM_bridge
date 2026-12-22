"""Exact checkpoint, architecture and initialization identities; step alone is insufficient."""
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
NAMESPACE='samsone356m_stage2_six_variants_eval_fp32_step4264_v1'
STEP=4264
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
DIRECT='published_model_only_skip_project_stage1'
STAGE1='completed_stage1_model_only_then_stage2'


def trace(start,stop):
    return tuple(range(start))+tuple(range(start,stop))*2+tuple(range(stop,32))


MODELS={
    'nonloop_choice_ce01':dict(package='samsone356m_nonloop_stage2_from_released_choice_ce01',
        route='samsone356m_nonloop_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_010729996066253',schema=473,stage='NONLOOP_DIRECT_S2_CHOICE_CE01',
        kind='native',slots=0,loops=1,core=None,schedule=tuple(range(32)),routers=(),
        added_parameters=0,output_projection=False,choice_weight=.1,initialization_kind=DIRECT),
    'mesh_choice_ce01':dict(package='samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01',
        route='samsone356m_mesh_l14_28x2_stage2_from_released_choice_ce01_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_010738292447688',schema=474,stage='MESH_R2M5_DIRECT_S2_CHOICE_CE01',
        kind='mesh',slots=5,loops=2,core=(13,28),schedule=trace(13,28),routers=ROUTERS,
        added_parameters=28830,output_projection=False,choice_weight=.1,initialization_kind=DIRECT),
    'mesh_final_read_output':dict(package='samsone356m_mesh_final_read_output_stage2',
        route='samsone356m_mesh_final_read_output_stage2_5slot_fp32_2epochs_gbs128_rf6e5_v1',
        run='formal_20261222_000928247176230',schema=469,stage='MESH_FINAL_READ_OUTPUT_STAGE2',
        kind='mesh',slots=5,loops=2,core=(13,28),schedule=trace(13,28),routers=ROUTERS,
        added_parameters=33630,output_projection=True,output_norm_eps=1e-5,choice_weight=0.,initialization_kind=STAGE1,
        nominal_stage1_source='samsone356m_mesh_l14_28x2_5slot_fp32_2epochs_gbs128_v1/formal_20261217_231654850910990/formal/checkpoints/model--step-23086.ckpt'),
    'mesh_l10_24':dict(package='samsone356m_mesh_l10_24x2_stage2_from_released',
        route='samsone356m_mesh_l10_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_010854588024350',schema=481,stage='MESH_L10_24_DIRECT_S2',
        kind='mesh',slots=5,loops=2,core=(9,24),schedule=trace(9,24),routers=ROUTERS,
        added_parameters=28830,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
    'mesh_l10_28':dict(package='samsone356m_mesh_l10_28x2_stage2_from_released',
        route='samsone356m_mesh_l10_28x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_010902163003239',schema=482,stage='MESH_L10_28_DIRECT_S2',
        kind='mesh',slots=5,loops=2,core=(9,28),schedule=trace(9,28),routers=ROUTERS,
        added_parameters=28830,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
    'mesh_l14_24':dict(package='samsone356m_mesh_l14_24x2_stage2_from_released',
        route='samsone356m_mesh_l14_24x2_stage2_from_released_5slot_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_010910036951267',schema=483,stage='MESH_L14_24_DIRECT_S2',
        kind='mesh',slots=5,loops=2,core=(13,24),schedule=trace(13,24),routers=ROUTERS,
        added_parameters=28830,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
}
BENCHMARK='mmau_pro_mcq'
ROWS=dict(mmau=1000,mmar=1000,mmau_pro_mcq=4592,adqa=3000)
SOURCE_ROWS,EXCLUDED_ROWS,UNIQUE_AUDIO=5305,713,5039
EXPECTED_SEAL='ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS={f'{m}-{t}':(m,t) for m in MODELS for t in ROWS}


def checkpoint(model):
    s=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    if benchmark not in ROWS:raise ValueError('unknown benchmark')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark


def source_fields(model,initialization,base=None):
    """Validate recorded source identities without loading a Stage1 model or ML library."""
    def valid(v):
        return (isinstance(v,dict) and type(v.get('bytes')) is int and v['bytes']>0
            and isinstance(v.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',v['sha256']))
    spec=MODELS[model]
    if not valid(initialization):raise ValueError('valid recorded initialization bytes/SHA required')
    if spec['initialization_kind']==DIRECT:
        if initialization['sha256']!=PUBLISHED_SHA256 or base is not None:
            raise ValueError('direct-S2 requires original published initialization without a Stage1/base pair')
    elif (not valid(base) or base['sha256']!=PUBLISHED_SHA256 or initialization['sha256']==PUBLISHED_SHA256):
        raise ValueError('Stage1-initialized S2 requires its recorded Stage1 and published base identities')
    value=dict(initialization_kind=spec['initialization_kind'],initialization_recorded=initialization)
    if base is not None:value['base_initialization_recorded']=base
    return value
