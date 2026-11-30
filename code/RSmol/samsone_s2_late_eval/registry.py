"""Explicit user-selected checkpoints; never discover a latest checkpoint."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=4264
NAMESPACE='samsone134m_s2_late_eval_fp32_step4264_v1'
MODELS={
    'l18_21x3':dict(route='samsone134m_s2_l18_21x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
                    run='formal_20261130_131111322100526',schema=2,package='samsone_s2_l18_21x3_concat_gate',
                    core=(17,18,19,20),schedule=tuple(range(17))+tuple(range(17,21))*3+tuple(range(21,30))),
    'l23_26x3':dict(route='samsone134m_s2_l23_26x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
                    run='formal_20261130_110904301092954',schema=2,package='samsone_s2_l23_26x3_concat_gate',
                    core=(22,23,24,25),schedule=tuple(range(22))+tuple(range(22,26))*3+tuple(range(26,30)))
}


def checkpoint(model):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
