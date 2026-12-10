"""Two exact completed checkpoints; explicit physical/outer/attention trajectories."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
STEP = 8526
NAMESPACE = 'samsone356m_hybrid_attn2_eval_fp32_step8526_v1'
BLOCKS = tuple((i,1) for i in range(28)) + tuple((i,2) for i in range(17,28)) + tuple((i,1) for i in range(28,32))
MODELS = {
    'hybrid_attn2': dict(package='samsone356m_s2_l18_28x2_hybrid_attn2', schema=10,
        run='formal_20261210_013403660379866', inner=(9,12,13,14,16,17,18,*range(21,31)), late=tuple(range(24,31))),
    'attn2_dual_prefix': dict(package='samsone356m_s2_l18_28x2_attn2_dual_prefix', schema=11,
        run='formal_20261210_013753480635204', inner=(*range(7,17),*range(28,31)), late=tuple(range(28,31))),
}
for _key, _spec in MODELS.items():
    _spec.update(route=_spec['package']+'_fp32_2epochs_gbs64_v1', blocks=BLOCKS,
        inner_paths=tuple((i,g) for i,g in BLOCKS if i in _spec['inner']),
        attentions=tuple((i,g,r) for i,g in BLOCKS for r in ((1,2) if i in _spec['inner'] else (1,))))
ROWS = dict(mmau=1000, mmar=1000, adqa=3000)
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint(model):
    s = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model, benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
