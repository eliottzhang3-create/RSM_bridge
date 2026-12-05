"""Shared CLI for submission, allocated-node evaluation and CPU analysis."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_eval import arguments as native
from samsone_eval import arguments as data_arguments
from . import config


def parse(argv=None):
    p = common.parser(__doc__)
    p.set_defaults(checkpoint=config.CHECKPOINT, text_model_dir=str(native.PACKAGE/'assets/smollm2-360m'))
    p.add_argument('target', choices=('4', '8', 'all'))
    p.add_argument('--initial-checkpoint', type=Path, default=config.INITIAL)
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--output-dir', type=Path, help='Exact independent experiment directory, including its target.')
    p.add_argument('--reference-root', type=Path,
                   default=common.REMOTE/'outputs/RSmol/samsone134m_eval_fp32_v1/float32')
    for name in ('dataset-dir', 'metadata-json', 'audio-root', 'evaluation-script'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--check-args', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose --check-args or --preflight-only')
    a.model, a.benchmark, a.dtype, a.parquet = 'full', 'mmar', 'float32', None
    a.output_dir = a.output_dir or a.output_root/('all' if a.target == 'all' else 'width'+a.target)
    data_arguments.resolve(a)
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    a.reference_dir = a.reference_root/'mmar'
    protected = (a.checkpoint.parent, a.initial_checkpoint.parent, a.reference_root, a.dataset_dir, a.audio_root)
    if any(a.output_dir == d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('experiment output must be separate from checkpoints, data and reference results')
    return a


def forwarded(a):
    result = [a.target]
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir', 'output_dir',
                'reference_root', 'dataset_dir', 'metadata_json', 'audio_root', 'evaluation_script'):
        value = getattr(a, key)
        if value is not None:
            result += ['--'+key.replace('_', '-'), str(value)]
    return result


def source_identity():
    # No imports of Torch or model code here: previews and analysis remain CPU-only.
    paths = [*config.PACKAGE.glob('*.py'), config.PACKAGE/'run.sh',
             config.ROOT/'run_samsone356m_layer_reversion_4gpu_3090.sh']
    from samsone356m_s2_eval.arguments import source_identity as original
    return common.sha(dict(reference=original('full'), experiment={
        p.relative_to(config.ROOT).as_posix(): common.file_sha(p) for p in paths}))
