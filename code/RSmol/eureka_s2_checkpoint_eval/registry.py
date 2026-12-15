"""Fixed human-supplied checkpoints; no latest discovery or training imports."""
from pathlib import Path
from eureka_audio.common import REMOTE,ROOT

PACKAGE=Path(__file__).resolve().parent
NAMESPACE='eureka_s2_checkpoint_eval_native_bf16_t512_v1'
ROWS=dict(mmau=1000,mmar=1000,adqa=3000)
STEP=8526
MODELS={
    'loop':dict(schema=7,package='eureka_s2_l9_15attn2_l18_26x2_options_answer',
        route='eureka_instruct_s2_l9_22x2_audioKV_delta_ce_addlora_r16a32_bm1_w02w08_bf16_1epoch_gbs32_8gpu3090_v1',
        run='formal_20261214_121110823484145',blocks=42,added=30349312),
    'baseline':dict(schema=2,package='eureka_s2_singlepass_lora_baseline',
        route='eureka_instruct_s2_singlepass_lora_baseline_bf16_1epoch_gbs32_8gpu3090_v1',
        run='formal_20261213_224842823918283',blocks=28,added=17432576)}


def checkpoint(model):
    s=MODELS[model]
    return REMOTE/'outputs/RSmol'/s['route']/s['run']/f'formal/checkpoints/model--step-{STEP}.ckpt'


def output(model,benchmark,root=None):
    return (Path(root) if root else REMOTE/'outputs/RSmol'/NAMESPACE)/model/MODELS[model]['run']/f'step-{STEP}'/benchmark
