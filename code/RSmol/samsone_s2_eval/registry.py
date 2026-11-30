"""Explicit user-selected checkpoints; never discover a latest checkpoint."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=4264
NAMESPACE='samsone134m_s2_eval_fp32_step4264_v1'
MODELS={
    'full':dict(route='samsone134m_s2_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1',
                run='formal_20261130_094043356544866',schema=1,package='samsone_s2_full_finetune',
                schedule=tuple(range(30))),
    'l11_14x3':dict(route='samsone134m_s2_l11_14x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
                     run='formal_20261130_105534326247596',schema=2,package='samsone_s2_l11_14x3_concat_gate',
                     schedule=tuple(range(10))+tuple(range(10,14))*3+tuple(range(14,30)))
}


def checkpoint(model):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
