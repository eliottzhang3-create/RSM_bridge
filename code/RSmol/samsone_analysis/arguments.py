import argparse
from pathlib import Path
from samsone_stage1 import common
from . import config


def parser(description):
    p = common.parser(description)
    p.add_argument('--method', choices=('cka','ablation','triplet','tracing'), required=True)
    p.add_argument('--task', choices=('calibration','mmau','mmar','reasonaqa'), required=True)
    p.add_argument('--source-manifest', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--stage', choices=('all','select'), default='all')
    p.add_argument('--permutation-repeats', type=int, default=100)
    p.add_argument('--check-args', action='store_true')
    return p


def parse(argv=None):
    p=parser('Native Samsone BF16 internal analysis, 8x3090')
    a=p.parse_args(argv)
    if (a.method,a.task) not in config.TASKS:
        p.error('invalid method/task combination')
    if a.stage=='select' and a.method!='tracing':
        p.error('--stage select is only for tracing')
    if a.permutation_repeats < 1:
        p.error('permutation count must be positive')
    a.source_manifest=a.source_manifest or config.source(a.method,a.task)
    a.manifest=a.manifest or config.REMOTE/f'data/{config.output_name(a.method,a.task)}/manifest.json'
    a.output_dir=a.output_dir or config.REMOTE/'outputs/RSmol'/config.output_name(a.method,a.task)
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.expanduser().absolute())
    if a.manifest.is_relative_to(a.output_dir) or a.source_manifest.is_relative_to(a.output_dir):
        p.error('input manifests must be outside owned outputs')
    return a


def forwarded(a):
    result=[]
    for key in ('method','task','checkpoint','text_model_dir','whisper_dir','source_manifest','manifest','output_dir','stage','permutation_repeats'):
        result.extend(('--'+key.replace('_','-'),str(getattr(a,key))))
    return result
