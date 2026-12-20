"""One exact schema457/direct-from-published Stage2 checkpoint, sealed4592 MCQs."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_stage2_from_released_eval.registry import MODELS, KEY, STEP, RELEASED, PUBLISHED_SHA256

PACKAGE = Path(__file__).resolve().parent
NAMESPACE = 'samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_fp32_step4264_v1'
BENCHMARK = 'mmau_pro_mcq'
ROWS = {BENCHMARK: 4592}
SOURCE_ROWS = 5305
EXCLUDED_ROWS = 713
UNIQUE_AUDIO = 5039
EXPECTED_SEAL = 'ac9712a064124e050dd13218c53bb86ce92e10b87fe196dde09a0ec021b0ea42'
TARGETS = {KEY: (KEY, BENCHMARK)}


def checkpoint(model=KEY):
    spec = MODELS[model]
    return common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model=KEY, benchmark=BENCHMARK, root=None):
    if benchmark != BENCHMARK:
        raise ValueError('this package evaluates only MMAU-Pro MCQ')
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
