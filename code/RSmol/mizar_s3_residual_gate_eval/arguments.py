"""Resolve explicit epoch checkpoints and the unchanged MMAU/MMAR assets."""
import argparse
from pathlib import Path
from .registry import (REMOTE,MODEL_DIR,ROUTES,OUTPUT_NAMESPACE,
                       TRAINING_GEOMETRY,EXPECTED_STEP,SUPPORTED_STEPS,DIAGNOSTIC_NAMESPACE,targets)
from .sources import route_root


def parse_args(mode='benchmark',argv=None):
    if mode not in ('benchmark','diagnostic'):raise ValueError('only MMAU/MMAR are enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',required=True,choices=('mmau','mmar'))
    p.add_argument('--eval-variant',required=True,choices=tuple(ROUTES))
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--step',type=int,choices=SUPPORTED_STEPS)
    p.add_argument('--runtime-config',type=Path)
    p.add_argument('--model-dir',type=Path,default=MODEL_DIR)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--check-args',action='store_true')
    p.add_argument('--parquet-batch-size',type=int,default=8)
    for name in ('dataset-dir','evaluation-script','metadata-json','parquet','audio-root'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args(argv)
    a.diagnostic=mode=='diagnostic'
    if a.diagnostic and (a.benchmark!='mmar' or a.step not in (None,4264)):
        p.error('MMAR20 diagnostics require MMAR and step4264')
    if a.checkpoint is None:
        a.step=a.step or EXPECTED_STEP
        a.checkpoint=targets(a.step)[a.eval_variant]
    inferred=next((step for step in SUPPORTED_STEPS if a.checkpoint.name==f'model--step-{step}.ckpt'),None)
    if inferred is None or a.step is not None and a.step!=inferred:
        p.error('checkpoint filename must match the selected step2132 or step4264')
    a.step=inferred
    if a.diagnostic and a.step!=4264:p.error('MMAR20 diagnostics require step4264')
    canonical=a.checkpoint.parent.name=='checkpoints' and a.checkpoint.parent.parent.name=='formal'
    a.run_root=a.checkpoint.parent.parent.parent if canonical else None
    if not canonical and (a.runtime_config is None or a.output_dir is None):
        p.error('noncanonical checkpoint requires --runtime-config and --output-dir')
    a.runtime_config=a.runtime_config or a.run_root/'formal/runtime.json'
    a.expected_step,a.expected_geometry=a.step,TRAINING_GEOMETRY
    a.route_root=route_root(a.eval_variant)
    namespace=DIAGNOSTIC_NAMESPACE if a.diagnostic else OUTPUT_NAMESPACE
    a.output_dir=a.output_dir or a.run_root/'eval'/namespace/a.benchmark/a.checkpoint.stem
    if a.parquet_batch_size<=0:p.error('parquet batch size must be positive')
    mmau=a.benchmark=='mmau'
    a.dataset_dir=a.dataset_dir or REMOTE/('data/MMAU_test_mini' if mmau else 'data/MMAR')
    a.metadata_json=a.metadata_json or a.dataset_dir/('mmau-test-mini.json' if mmau else 'MMAR-meta.json')
    a.evaluation_script=a.evaluation_script or a.dataset_dir/('evaluation.py' if mmau else 'code/evaluation.py')
    a.parquet=(a.parquet or a.dataset_dir/'test_mini.parquet') if mmau else None
    a.audio_root=a.audio_root or a.dataset_dir/('test-mini-audios' if mmau else 'mmar-audio')
    for name,value in vars(a).items():
        if isinstance(value,Path):setattr(a,name,value.expanduser().resolve())
    return a


def printable(args):
    return {name:str(value) if isinstance(value,Path) else value for name,value in vars(args).items() if not name.startswith('_')}
