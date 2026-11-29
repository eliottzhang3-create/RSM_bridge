"""Three selected S3 residual-gate runs, with explicit epoch checkpoint selection."""
import json
from pathlib import Path
PACKAGE=Path(__file__).resolve().parent
ROOT=PACKAGE.parent
REMOTE=Path('/hpc_stor03/sjtu_home/jinwei.zhang')
MODEL_DIR=REMOTE/'models/Mizar159M'
BENCHMARKS=('mmau','mmar')
EXPECTED_STEP=4264
SUPPORTED_STEPS=(2132,4264)
TRAINING_GEOMETRY=(8,4,4)
SOURCE_CACHE=ROOT/'log/mizar_s3_residual_gate_eval_sources'
OUTPUT_NAMESPACE='mizar_s3_residual_gate_eval_20261129_v2'
DIAGNOSTIC_NAMESPACE='mizar_s3_residual_gate_mmar20_20261129_v1'
ROUTES={}
for name,start,width in (('l11_14x3',10,4),('l17_20x3',16,4),('l21_25x3',20,5)):
    successor=start+width+1
    ROUTES[name]=dict(route=f'mizar_s3_{name}_residual_sigmoid_gate2_bias2_l{successor}_center20_2epochs_v1',
        source_relative=f'mizar_s3_{name}_residual_gate',state_count=459,
        schedule=tuple(range(start))+tuple(range(start,start+width))*3+tuple(range(start+width,30)),
        core=tuple(range(start,start+width)),trainable=tuple(range(start,start+width+1)),
        loop_entries=(start,start+width,start+2*width),gated_ends=(start+2*width-1,start+3*width-1),
        successor=successor,prompt_padding_visible=True)


def variant_spec(variant):
    if variant not in ROUTES:raise ValueError('unsupported S3 residual-gate model: '+str(variant))
    result=dict(ROUTES[variant])
    result['revision']='current_checkout'
    return result


def targets(step=EXPECTED_STEP):
    if step not in SUPPORTED_STEPS:raise ValueError('supported checkpoint steps: 2132, 4264')
    records=json.loads((PACKAGE/'targets.json').read_text(encoding='utf-8'))
    if set(records)!=set(ROUTES) or any(not isinstance(p,str) or not p.startswith('/') or not p.endswith('/formal/checkpoints/model--step-4264.ckpt') for p in records.values()):
        raise ValueError('selected three-checkpoint bindings differ')
    return {name:Path(path).with_name(f'model--step-{step}.ckpt') for name,path in records.items()}
