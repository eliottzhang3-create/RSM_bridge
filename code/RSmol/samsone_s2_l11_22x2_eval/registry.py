"""Explicit user-selected checkpoints; never discover a latest checkpoint."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=4264
NAMESPACE='samsone134m_s2_l11_22x2_eval_fp32_step4264_v1'
MODELS={
    'l11_22x2':dict(route='samsone134m_s2_l11_22x2_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
                    run='formal_20261130_145348165513732',schema=2,package='samsone_s2_l11_22x2_concat_gate',
                    core=tuple(range(10,22)),passes=2,
                    schedule=tuple(range(10))+tuple(range(10,22))*2+tuple(range(22,30)))
}


def checkpoint(model):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
