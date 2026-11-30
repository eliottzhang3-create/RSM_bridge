"""Explicit user-selected checkpoints; never discover a latest checkpoint."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=4264
NAMESPACE='samsone134m_s2_ranges_eval_fp32_step4264_v1'
MODELS={
    'l9_12x3':dict(route='samsone134m_s2_l9_12x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
                    run='formal_20261130_161621627269866',schema=2,package='samsone_s2_l9_12x3_concat_gate',
                    core=(8,9,10,11),schedule=tuple(range(8))+tuple(range(8,12))*3+tuple(range(12,30))),
    'l16_19x3':dict(route='samsone134m_s2_l16_19x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
                    run='formal_20261130_161646501062335',schema=2,package='samsone_s2_l16_19x3_concat_gate',
                    core=(15,16,17,18),schedule=tuple(range(15))+tuple(range(15,19))*3+tuple(range(19,30)))
}


def checkpoint(model):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
