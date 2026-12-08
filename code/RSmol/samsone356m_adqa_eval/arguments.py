"""Dependency-light ADQA arguments; retain the established MMAR inference policy."""
from pathlib import Path
from samsone_stage1 import common
from . import registry


def protocol(dtype='float32'):
    if dtype != 'float32':
        raise ValueError('ADQA comparison requires float32')
    value = common.protocol(dtype)
    value.update(model='Samsone356M', benchmark='ADQA-Bench_eval', expected_rows=registry.ROWS,
                 batch_size=1, seed=1234, tf32=False, autocast=False,
                 training='NOT_RUN', failed_rows='stop_and_resume_no_skips',
                 official_scoring='local_top1_from_public_ADQA_spec_not_official_script')
    return value


def parser(description, submission=False):
    p = common.parser(description)
    p.set_defaults(checkpoint=None, text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', *registry.MODELS))
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--model', choices=tuple(registry.MODELS), required=True)
    p.add_argument('--initial-checkpoint', type=Path, default=registry.RELEASED)
    p.add_argument('--dataset-dir', type=Path, default=common.REMOTE/'data/ADQA')
    p.add_argument('--metadata-json', type=Path, help='Defaults to DATASET_DIR/eval.jsonl.')
    p.add_argument('--output-root', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--dtype', choices=('float32',), default='float32')
    p.add_argument('--check-args', action='store_true')
    p.add_argument('--expected-catalog-sha256', help='Submission-time common3000-input content binding.')
    p.add_argument('--expected-native-prompt-sha256', help='Submission-time common native prompt token binding.')
    return p


def resolve(a):
    protocol(a.dtype)
    if a.model not in registry.MODELS:
        raise ValueError('resolve exactly one registered model')
    a.benchmark = 'adqa'
    a.checkpoint = a.checkpoint or registry.checkpoint(a.model)
    a.metadata_json = a.metadata_json or a.dataset_dir/'eval.jsonl'
    a.output_dir = a.output_dir or registry.output(a.model, a.output_root)
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    for protected in (a.dataset_dir, a.checkpoint.parent, a.initial_checkpoint.parent):
        if (a.output_dir == protected or a.output_dir.is_relative_to(protected)
                or protected.is_relative_to(a.output_dir)):
            raise ValueError('evaluation output must be separate from dataset and checkpoint directories')
    return a


def parse(argv=None):
    return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    values = ['--model', a.model, '--dtype', 'float32']
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir',
                'dataset_dir', 'metadata_json', 'output_dir'):
        values += ['--'+key.replace('_', '-'), str(getattr(a, key))]
    if a.expected_catalog_sha256 is not None:
        values += ['--expected-catalog-sha256', a.expected_catalog_sha256]
    if a.expected_native_prompt_sha256 is not None:
        values += ['--expected-native-prompt-sha256', a.expected_native_prompt_sha256]
    return values


def source_identity(model):
    from samsone356m_eval import arguments as native
    paths = [*registry.PACKAGE.glob('*.py'), registry.PACKAGE/'run.sh',
             common.ROOT/'run_samsone356m_adqa_eval_3090.sh', common.ROOT/'run_samsone356m_adqa_eval_4090.sh']
    if model == 'delta_reentry_sigmoid0':
        from samsone356m_suffix_kv_eval.arguments import source_identity as backend_identity
        backend = backend_identity(model)
    elif model == 'full':
        from samsone356m_s2_eval.arguments import source_identity as backend_identity
        backend = backend_identity(model)
    else:
        backend = native.source_identity()
    return common.sha(dict(backend=backend, adaptation={p.relative_to(common.ROOT).as_posix():common.file_sha(p) for p in paths}))
