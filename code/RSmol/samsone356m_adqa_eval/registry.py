"""Exact requested checkpoints, each with its existing strict model backend."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROWS = 3000
NAMESPACE = 'samsone356m_adqa_eval_fp32_v1'
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'
MODELS = {
    'delta_reentry_sigmoid0': dict(
        backend='samsone356m_suffix_kv_eval.runtime', backend_model='delta_reentry_sigmoid0',
        schema=6, step=8526, logical_layers=54,
        route='samsone356m_s2_l18_28x3_delta_reentry_sigmoid0_fp32_2epochs_gbs64_v1',
        run='formal_20261207_225158600335252'),
    'full': dict(backend='samsone356m_s2_eval.runtime', backend_model='full',
        schema=1, step=12789, logical_layers=32,
        route='samsone356m_s2_full_projector_lm_frozen_embed_fp32_3epochs_gbs64_v1',
        run='formal_20261203_171653358432114'),
    'original': dict(backend='samsone356m_eval.runtime', backend_model=None,
        schema=None, step=None, logical_layers=32, route='released_samsone356m', run='released'),
}


def checkpoint(model):
    spec = MODELS[model]
    if model == 'original':
        return RELEASED
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{spec["step"]}.ckpt'


def output(model, root=None):
    spec = MODELS[model]
    step = f'step-{spec["step"]}' if spec['step'] is not None else 'released'
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/spec['run']/step/'adqa'
