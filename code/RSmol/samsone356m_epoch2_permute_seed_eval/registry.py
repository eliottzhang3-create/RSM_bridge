"""Exact T1-T4 checkpoints; training identity never changes benchmark order or eval seed."""
import copy
from pathlib import Path
import re
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
NAMESPACE='samsone356m_epoch2_permute_seed_eval_fp32_step4264_v1'
STEP=4264
EVALUATION_SEED=1234
RELEASED=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
PUBLISHED_SHA256='8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
ROUTERS=('write_pre','read_pre','write_0','read_0','write_1','read_final')
DIRECT='published_model_only_skip_project_stage1'
PERMUTED=dict(version='s2_epoch2_uniform24_v1',permutation_seed=1234,
    epoch1='original',epoch2='uniform_all24_including_identity',
    key='dataset_seal+sample_key+epoch2+permutation_seed',
    gold='inverse original slot index; preserve original answer body',
    rng='SHA256 rejection sampling; no global/rank/worker RNG')
ORIGINAL=dict(epoch1='original',epoch2='original')
MESH_TRACE=tuple(range(13))+tuple(range(13,24))*2+tuple(range(24,32))
MODELS={
    't1':dict(package='samsone356m_t1_nonloop_epoch2_permute',
        route='samsone356m_t1_nonloop_epoch2_permute_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_145903033622755',schema=491,stage='T1_DIRECT_S2',
        experiment_id='T1',training_seed=1234,training_text_view_policy=copy.deepcopy(PERMUTED),
        kind='native',slots=0,loops=1,core=None,schedule=tuple(range(32)),routers=(),
        added_parameters=0,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
    't2':dict(package='samsone356m_t2_mesh_l14_24_epoch2_permute',
        route='samsone356m_t2_mesh_l14_24_epoch2_permute_5slot_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_150453611966425',schema=492,stage='T2_DIRECT_S2',
        experiment_id='T2',training_seed=1234,training_text_view_policy=copy.deepcopy(PERMUTED),
        kind='mesh',slots=5,loops=2,core=(13,24),schedule=MESH_TRACE,routers=ROUTERS,
        added_parameters=28830,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
    't3':dict(package='samsone356m_t3_mesh_l14_24_seed2026',
        route='samsone356m_t3_mesh_l14_24_seed2026_5slot_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_151039633242928',schema=493,stage='T3_DIRECT_S2',
        experiment_id='T3',training_seed=2026,training_text_view_policy=copy.deepcopy(ORIGINAL),
        kind='mesh',slots=5,loops=2,core=(13,24),schedule=MESH_TRACE,routers=ROUTERS,
        added_parameters=28830,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
    't4':dict(package='samsone356m_t4_nonloop_seed2026',
        route='samsone356m_t4_nonloop_seed2026_fp32_2epochs_gbs128_s1lr_v1',
        run='formal_20261222_151443575130937',schema=494,stage='T4_DIRECT_S2',
        experiment_id='T4',training_seed=2026,training_text_view_policy=copy.deepcopy(ORIGINAL),
        kind='native',slots=0,loops=1,core=None,schedule=tuple(range(32)),routers=(),
        added_parameters=0,output_projection=False,choice_weight=0.,initialization_kind=DIRECT),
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


def training_fields(model,recipe=None):
    """Stdlib-only recorded training provenance, distinct from fixed evaluation."""
    s=MODELS[model]
    value=dict(experiment_id=s['experiment_id'],training_seed=s['training_seed'],
        training_text_view_policy=copy.deepcopy(s['training_text_view_policy']),
        evaluation_seed=EVALUATION_SEED,evaluation_option_order='original_benchmark_order')
    if recipe is not None and (recipe.get('experiment_id')!=value['experiment_id']
            or recipe.get('seed')!=value['training_seed'] or recipe.get('text_view_policy')!=value['training_text_view_policy']):
        raise ValueError('registered experiment/training seed/text-view policy differs')
    return value


def source_fields(model,initialization,base=None):
    if (model not in MODELS or not isinstance(initialization,dict)
            or type(initialization.get('bytes')) is not int or initialization['bytes']<=0
            or not isinstance(initialization.get('sha256'),str)
            or not re.fullmatch('[0-9a-f]{64}',initialization['sha256'])
            or initialization['sha256']!=PUBLISHED_SHA256 or base is not None):
        raise ValueError('direct-S2 requires published initialization bytes/SHA without a Stage1/base pair')
    return dict(initialization_kind=DIRECT,initialization_recorded=initialization)
