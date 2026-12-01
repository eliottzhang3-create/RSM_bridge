"""Exact registered merged-data runs; never choose a latest checkpoint."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE=Path(__file__).resolve().parent
ROOT=common.ROOT
STEP=12336
NAMESPACE='samsone134m_ac_full_avqa_eval_fp32_step12336_v1'
TRAINING_FORMAT='samsone_full_ac_filtered_s2_union_v1'
MODELS={
    'l11_25x3':dict(route='samsone134m_ac_full_avqa_l11_25x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
        run='formal_20261201_085427850546290',schema=2,package='samsone_s2_l11_25x3_concat_gate',
        core=tuple(range(10,25)),schedule=tuple(range(10))+tuple(range(10,25))*3+tuple(range(25,30))),
    'l11_22x3':dict(route='samsone134m_ac_full_avqa_l11_22x3_concat_gate_frozen_embed_fp32_2epochs_gbs128_v1',
        run='formal_20261201_092517276599273',schema=2,package='samsone_s2_l11_22x3_concat_gate',
        core=tuple(range(10,22)),schedule=tuple(range(10))+tuple(range(10,22))*3+tuple(range(22,30))),
    'full':dict(route='samsone134m_ac_full_avqa_full_projector_lm_frozen_embed_fp32_2epochs_gbs128_v1',
        run='formal_20261201_105252303734358',schema=1,package='samsone_s2_full_finetune',
        core=(),schedule=tuple(range(30))),
}


def checkpoint(model):
    spec=MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
