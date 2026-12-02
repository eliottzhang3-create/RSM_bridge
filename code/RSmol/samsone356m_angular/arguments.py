"""Shared public submission, extraction and CPU analysis arguments."""
from pathlib import Path
from samsone_stage1 import common
from . import config


def parse(argv=None):
    p = common.parser('Samsone356M last-token angular distances, full ReasonAQA5000, 4x3090')
    p.set_defaults(checkpoint=config.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt',
                   text_model_dir=str(config.TEXT_ASSETS))
    p.add_argument('--task', choices=config.TASKS, required=True)
    p.add_argument('--source-manifest', type=Path, help='Existing full native tracing manifest, NOT selection.json or selected500')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--bootstrap-repeats', type=int, default=2000)
    p.add_argument('--bootstrap-seed', type=int, default=config.SEED)
    p.add_argument('--analysis-dir', type=Path, help='Separate CPU analysis destination, inside this output; defaults to analysis_b2000_seed1234')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--check-args', action='store_true')
    a = p.parse_args(argv)
    if a.bootstrap_repeats < 1: p.error('bootstrap-repeats must be positive')
    if not 0 <= a.bootstrap_seed < 2**32: p.error('bootstrap-seed must be in [0, 2**32)')
    a.source_manifest = a.source_manifest or config.source(a.task)
    a.manifest = a.manifest or config.REMOTE/f'data/{config.name(a.task)}/manifest.json'
    a.output_dir = a.output_dir or config.REMOTE/'outputs/RSmol'/config.name(a.task)
    for k, v in vars(a).items():
        if isinstance(v, Path): setattr(a, k, v.expanduser().resolve())
    a.analysis_dir = a.analysis_dir or a.output_dir/f'analysis_b{a.bootstrap_repeats}_seed{a.bootstrap_seed}'
    if (a.manifest.is_relative_to(a.output_dir) or a.source_manifest.is_relative_to(a.output_dir)
            or a.manifest == a.source_manifest):
        p.error('new manifest and original source must be distinct and outside owned output')
    if not a.analysis_dir.is_relative_to(a.output_dir) or a.analysis_dir == a.output_dir:
        p.error('analysis-dir must be a subdirectory of output-dir')
    return a


def forwarded(a):
    result = []
    for k in ('task', 'checkpoint', 'text_model_dir', 'whisper_dir', 'source_manifest',
              'manifest', 'output_dir', 'bootstrap_repeats', 'bootstrap_seed', 'analysis_dir'):
        result.extend(('--'+k.replace('_', '-'), str(getattr(a, k))))
    return result
