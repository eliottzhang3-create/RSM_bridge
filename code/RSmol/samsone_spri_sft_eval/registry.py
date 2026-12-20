"""Two exact SFT final checkpoints; model identity is independent of step4264."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
RELEASED = common.REMOTE/'models/Samsone/samsone_134m_model_bf16.ckpt'
NAMESPACE = 'samsone134m_spri_sft_eval_fp32_step4264_v1'
STEP = 4264
LOOP_TRACE = list(range(5))+list(range(5,25))*2+list(range(25,30))
MODELS = {
    'loop': dict(package='samsone_spri_loop_sft', schema=471, stage='LOOP_SFT',
        route='samsone134m_spri4_loop_5_20x2_5_s2_direct_fp32_2epochs_gbs128_ce_v1',
        run='formal_20261219_183722031694933', slots=50, moe_calls=40, trace=LOOP_TRACE),
    'nonloop': dict(package='samsone_spri_nonloop_sft', schema=472, stage='NONLOOP_SFT',
        route='samsone134m_spri4_nonloop_s2_direct_fp32_2epochs_gbs128_ce_v1',
        run='formal_20261218_235553669599662', slots=30, moe_calls=20, trace=list(range(30))),
}
ROWS = dict(mmau=1000, mmar=1000, adqa=3000)
TARGETS = {f'{model}-{task}': (model, STEP, task) for model in MODELS for task in ROWS}


def checkpoint(model):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark


def selected(target):
    if target == 'all': return tuple(TARGETS)
    if target in MODELS: return tuple(key for key, value in TARGETS.items() if value[0] == target)
    if target in TARGETS: return (target,)
    raise ValueError('unregistered SFT evaluation target')
