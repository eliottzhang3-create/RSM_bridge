"""Exact registered checkpoint; no latest-file discovery."""
from pathlib import Path
from samsone_stage1 import common
PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=12789
NAMESPACE='samsone356m_loopedqwen_eval_fp32_step12789_v1'
MODELS={'l14_25x3_loopedqwen':dict(route='samsone356m_s2_l14_25x3_loopedqwen_fp32_3epochs_gbs64_v1',run='formal_20261205_232636931715154',schema=4,package='samsone356m_s2_l14_25x3_loopedqwen',
    core=tuple(range(13,25)),schedule=tuple(range(13))+tuple(range(13,25))*3+tuple(range(25,32)))}

def checkpoint(model):
    s=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'

def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
