"""Exact registered checkpoint; no latest-file discovery."""
from pathlib import Path
from samsone_stage1 import common
PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=8912
NAMESPACE='samsone134m_cot3_eval_fp32_step8912_v1'
MODELS={'l11_25x4_cot3_lambda0p01':dict(route='samsone134m_audiomcq_cot3_l11_25x4_lora8_gate_fp32_2epochs_gbs128_lambda0p01_v1',run='formal_20261205_121958817266841',schema=4,package='samsone_cot3_l11_25x4_lora',
    core=tuple(range(10,25)),schedule=tuple(range(10))+tuple(range(10,25))*4+tuple(range(25,30)))}

def checkpoint(model):
    s=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'

def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
