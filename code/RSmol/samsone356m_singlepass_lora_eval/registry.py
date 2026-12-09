"""One exact completed schema7 checkpoint, three independent full benchmarks."""
from pathlib import Path
from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROOT = common.ROOT
KEY = 'singlepass_lora_baseline'
STEP = 8526
RUN = 'formal_20261208_134232441835190'
NAMESPACE = 'samsone356m_singlepass_lora_eval_fp32_step8526_v1'
MODELS = {KEY: dict(route='samsone356m_s2_singlepass_lora_baseline_fp32_2epochs_gbs64_v1',
    run=RUN, schema=7, package='samsone356m_s2_singlepass_lora_baseline', schedule=tuple(range(32)))}
ROWS = dict(mmau=1000, mmar=1000, adqa=3000)
RELEASED = common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt'


def checkpoint():
    return common.REMOTE/'outputs/RSmol'/MODELS[KEY]['route']/RUN/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(benchmark, root=None):
    return (Path(root) if root else common.REMOTE/'outputs/RSmol'/NAMESPACE)/KEY/RUN/f'step-{STEP}'/benchmark
