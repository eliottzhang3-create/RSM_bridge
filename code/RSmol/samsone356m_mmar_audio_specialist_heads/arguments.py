"""CLI parsing is independent of Torch, audio libraries and remote assets."""
from pathlib import Path
from samsone_stage1 import common
from . import config


def parse(argv=None):
    p = common.parser(__doc__)
    p.set_defaults(checkpoint=config.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt',
                   text_model_dir=str(config.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    for key, default in dict(metadata_json=config.REMOTE/'data/MMAR/MMAR-meta.json',
                             audio_root=config.REMOTE/'data/MMAR/mmar-audio',
                             evaluation_script=config.REMOTE/'data/MMAR/code/evaluation.py',
                             manifest=config.REMOTE/'data'/config.NAMESPACE/'manifest.json',
                             output_dir=config.REMOTE/'outputs/RSmol'/config.NAMESPACE).items():
        p.add_argument('--'+key.replace('_', '-'), type=Path, default=default)
    p.add_argument('--ks', type=int, nargs='+', default=[10, 20, 30])
    p.add_argument('--primary-k', type=int, default=20)
    p.add_argument('--bootstrap-repeats', type=int, default=2000)
    p.add_argument('--random-repeats', type=int, default=1000)
    p.add_argument('--check-args', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose check-args or preflight-only')
    a.ks = sorted(set(a.ks))
    if (not a.ks or min(a.ks) < 1 or max(a.ks) > 480 or a.primary_k not in a.ks
            or min(a.bootstrap_repeats, a.random_repeats) < 1):
        p.error('ks must be 1..480, include primary-k, and repeats must be positive')
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, Path(config.canonical(value.expanduser().absolute())))
    a.text_model_dir = config.canonical(str(Path(a.text_model_dir).expanduser().absolute()))
    a.whisper_dir = config.canonical(a.whisper_dir)
    for protected in (a.checkpoint.parent, a.metadata_json.parent, a.audio_root,
                      a.manifest.parent, Path(a.text_model_dir), Path(a.whisper_dir).absolute()):
        if (a.output_dir == protected or a.output_dir.is_relative_to(protected)
                or protected.is_relative_to(a.output_dir)):
            raise ValueError('output must be separate from model/data/config/manifest inputs')
    return a


def forwarded(a):
    out = []
    for key in ('checkpoint', 'text_model_dir', 'whisper_dir', 'metadata_json', 'audio_root',
                'evaluation_script', 'manifest', 'output_dir', 'primary_k',
                'bootstrap_repeats', 'random_repeats'):
        out.extend(['--'+key.replace('_', '-'), str(getattr(a, key))])
    return out + ['--ks', *map(str, a.ks)]


def source_files():
    """Explicit dependency inventory, also used to generate the Git sync list."""
    files = [*config.PACKAGE.glob('*.py'), config.PACKAGE/'run.sh',
             config.ROOT/('run_'+config.NAME+'_3090.sh'),
             config.ROOT/'samsone356m_attention_knockout/__init__.py',
             config.ROOT/'samsone356m_attention_knockout/gold.py',
             config.ROOT/'samsone356m_eval/__init__.py',
             config.ROOT/'samsone356m_eval/model.py',
             config.ROOT/'scripts/evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py',
             config.ROOT/'scripts/evaluate_mmar_5_10x2_5_mesh_mellow.py']
    for folder in ('samsone_stage1', 'samsone356m_eval/assets'):
        files += [p for p in (config.ROOT/folder).rglob('*')
                  if p.is_file() and p.suffix in ('.py', '.json', '.sh')]
    return sorted(set(files))


def source_identity():
    return common.sha({p.relative_to(config.ROOT).as_posix():
                       common.sha(p.read_text(encoding='utf-8')) for p in source_files()})
