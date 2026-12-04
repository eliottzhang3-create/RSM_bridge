"""Dependency-light public arguments shared by preparation and compute jobs."""
import argparse
from pathlib import Path
from . import config

def parse(argv=None):
    p = argparse.ArgumentParser(description='Eureka native tracing/angular on four 5090 GPUs')
    p.add_argument('--method', choices=('tracing','angular'), required=True)
    p.add_argument('--task', choices=('mmar','mmau','reasonaqa'), required=True)
    p.add_argument('--model-dir', type=Path, default=config.REMOTE/'models/Eureka')
    p.add_argument('--source-manifest', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--stage', choices=('all','select'), default='all')
    p.add_argument('--bootstrap-repeats', type=int, default=2000)
    p.add_argument('--bootstrap-seed', type=int, default=config.SEED)
    p.add_argument('--analysis-dir', type=Path)
    p.add_argument('--check-args', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args(argv)
    if a.method == 'angular' and (a.task != 'reasonaqa' or a.stage != 'all'):
        p.error('angular requires full ReasonAQA5000 and stage all')
    if a.bootstrap_repeats < 1 or not 0 <= a.bootstrap_seed < 2**32: p.error('invalid bootstrap settings')
    a.source_manifest = a.source_manifest or config.source(a.task)
    a.manifest = a.manifest or config.REMOTE/'data'/config.input_name(a.task)/'manifest.json'
    a.output_dir = a.output_dir or config.REMOTE/'outputs/RSmol'/config.output_name(a.method,a.task)
    for key, value in vars(a).items():
        if isinstance(value,Path): setattr(a,key,value.expanduser().resolve())
    a.analysis_dir = a.analysis_dir or a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed{a.bootstrap_seed}'
    if (a.manifest == a.source_manifest or a.manifest.is_relative_to(a.output_dir)
            or a.source_manifest.is_relative_to(a.output_dir) or a.output_dir==a.model_dir
            or a.output_dir.is_relative_to(a.model_dir) or a.model_dir.is_relative_to(a.output_dir)):
        p.error('model, input manifests and owned output must be separate')
    if a.analysis_dir == a.output_dir or not a.analysis_dir.is_relative_to(a.output_dir):
        p.error('analysis-dir must be a subdirectory of output-dir')
    return a

def forwarded(a):
    result=[]
    for key in ('method','task','model_dir','source_manifest','manifest','output_dir','stage',
                'bootstrap_repeats','bootstrap_seed','analysis_dir'):
        result += ['--'+key.replace('_','-'),str(getattr(a,key))]
    return result
