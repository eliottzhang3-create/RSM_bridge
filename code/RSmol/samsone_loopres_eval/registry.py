"""Only the user-selected final LoopRes run; no latest-checkpoint discovery."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=12336
NAMESPACE='samsone134m_ac_full_avqa_l11_22x3_loopres_eval_fp32_step12336_v1'
TRAINING_FORMAT='samsone_full_ac_filtered_s2_union_v1'
MODEL='l11_22x3_loopres'
SCHEDULE=tuple(range(10))+tuple(range(10,22))*3+tuple(range(22,30))
MODELS={MODEL:dict(route='samsone134m_ac_full_avqa_l11_22x3_loopres_frozen_embed_fp32_2epochs_gbs128_v1',
    run='formal_20261201_162639566531639',schema=3,package='samsone_s2_l11_22x3_loopres',
    core=tuple(range(10,22)),schedule=SCHEDULE)}
RECURRENCE=dict(layers_one_based=list(range(11,23)),passes=3,schedule_zero_based=list(SCHEDULE),
    logical_layers=54,architecture='LoopRes',blocks_one_based=[[11,16],[17,22]],attn_res_blocks=2,
    previous_step=1,prelude_always_visible=True,
    partial_sum='attention and MLP updates; reset to None at every block',
    sources='prelude + previous-loop blocks + current completed blocks + partial update sum',
    readout_sources=['P','B2.1','B2.2','B3.1','B3.2'],query_initialization='zeros',
    static_key_initialization='N(0,1)',read_norm_initialization='ones; native rms_norm_eps',
    read_backend='pytorch_fp32',read_calls=73,max_sources=5,gate=None,
    scope='all sequence positions',detach=False,final_norm_calls=1)
BLOCK_TRACE=((1,1,16),(1,2,22),(2,1,28),(2,2,34),(3,1,40),(3,2,46))


def read_trace():
    """Explicit architecture oracle, independent of the forward's sliding list."""
    starts={
        (1,1):('P',),(1,2):('P','B1.1'),
        (2,1):('P','B1.1','B1.2'),(2,2):('P','B1.1','B1.2','B2.1'),
        (3,1):('P','B2.1','B2.2'),(3,2):('P','B2.1','B2.2','B3.1'),
    }
    result=[]
    for step in (1,2,3):
        for block,first in ((1,10),(2,16)):
            sources=starts[step,block];partial=f'U{step}.{block}'
            for physical in range(first,first+6):
                result.append((step,physical,'attention',sources if physical==first else (*sources,partial)))
                result.append((step,physical,'mlp',(*sources,partial)))
    return (*result,(3,-1,'readout',('P','B2.1','B2.2','B3.1','B3.2')))


READ_TRACE=read_trace()


def checkpoint(model=MODEL):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
