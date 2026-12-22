"""Exact schema484 checkpoint and fixed four-benchmark protocols."""
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
KEY='mesh_adqa1000'
NAMESPACE='samsone356m_mesh_adqa1000_eval_fp32_step4264_v1'
STEP=4264
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
TRAINING_DATA=common.REMOTE/'data/Mizar/s2_samsone_adqa1000_replace_avqa_v3'
TRAINING_FORMAT='samsone_s2_adqa1000_replace_avqa_v3'
PUBLISHED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
DIRECT='published_model_only_skip_project_stage1'
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
MODELS={KEY:dict(package='samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000',
    route='samsone356m_mesh_l14_28x2_stage2_from_released_adqa1000_5slot_fp32_2epochs_gbs128_s1lr_v1',
    run='formal_20261222_135538436083379',schema=484,stage='MESH_DIRECT_S2_ADQA1000',
    kind='mesh',slots=5,loops=2,core=(13,28),schedule=tuple(range(13))+tuple(range(13,28))*2+tuple(range(28,32)),
    routers=ROUTERS,added_parameters=28830,output_projection=False,choice_weight=0.,initialization_kind=DIRECT)}
BENCHMARK='mmau_pro_mcq'
ROWS=dict(mmau=1000,mmar=1000,mmau_pro_mcq=4592,adqa=3000)
SOURCE_ROWS,EXCLUDED_ROWS,UNIQUE_AUDIO=5305,713,5039
EXPECTED_SEAL='ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS={f'{m}-{t}':(m,t) for m in MODELS for t in ROWS}


def checkpoint(model=KEY):
    s=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    if benchmark not in ROWS:raise ValueError('unknown benchmark')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark


def source_fields(model,initialization,base=None):
    if (model not in MODELS or not isinstance(initialization,dict)
            or type(initialization.get('bytes')) is not int or initialization['bytes']<=0
            or initialization.get('sha256')!=PUBLISHED_SHA256 or base is not None):
        raise ValueError('schema484 requires published model-only initialization without Stage1/base pair')
    return dict(initialization_kind=DIRECT,initialization_recorded=initialization)


def dataset_fields(restored):
    if (restored.get('training_dataset_format')!=TRAINING_FORMAT
            or not re.fullmatch('[0-9a-f]{64}',str(restored.get('training_dataset_seal_recorded')))):
        raise ValueError('schema484 requires recorded sealed S2-v3 ADQA1000 dataset identity')
    return dict(training_dataset_format=TRAINING_FORMAT,
        training_dataset_seal_recorded=restored['training_dataset_seal_recorded'])
