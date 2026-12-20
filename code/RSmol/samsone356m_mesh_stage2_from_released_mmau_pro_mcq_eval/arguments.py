"""Offline FP32/no-cache/greedy100, original native per-clip30s/mono policy."""
import hashlib
import json
from pathlib import Path
from samsone_stage1 import common
from . import registry

BINDINGS = ('catalog', 'native_prompt', 'assets', 'checkpoint', 'source')


def protocol(benchmark=registry.BENCHMARK, dtype='float32'):
    if benchmark != registry.BENCHMARK or dtype != 'float32':
        raise ValueError('fixed MMAU-Pro MCQ / FP32 protocol required')
    value = common.protocol(dtype)
    value.update(model='Samsone356M_Stage2', official_scoring=False,
        scoring='mmar_string_match_transferred_v1', benchmark=benchmark,
        expected_rows=registry.ROWS[benchmark], manifest_seal_sha256=registry.EXPECTED_SEAL,
        generation='explicit_greedy_full_prefix', use_cache=False, seed=1234,
        tf32=False, autocast=False, batch_size=1, training='NOT_RUN',
        memory_reset='per_full_forward', audio_encoding='one_batch_per_question',
        multi_audio='original_order_native_SEP_between_clips',
        audio_prefix_length='1+51*N', crop='first30s_or_right_zero_pad_PER_CLIP',
        spatial_audio='native_channel_mean_mono; spatial_channels_not_preserved',
        max_new_tokens=100)
    return value


def parser(description, submission=False):
    p = common.parser(description)
    p.set_defaults(checkpoint=None, benchmark=registry.BENCHMARK, dtype='float32',
        text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', *registry.MODELS))
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--model', choices=tuple(registry.MODELS), required=True)
    p.add_argument('--initial-checkpoint', type=Path, default=registry.RELEASED)
    p.add_argument('--dataset-dir', type=Path, default=common.REMOTE/'data/MMAUpro')
    for name in ('manifest-dir', 'parquet', 'audio-root', 'audio-zip', 'output-dir', 'output-root'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--evaluation-script', type=Path, default=common.REMOTE/'data/MMAR/code/evaluation.py',
                   help='Existing MMAR string_match reference, SHA/AST-verified without importing its CLI')
    p.add_argument('--check-args', action='store_true')
    for key in BINDINGS:
        p.add_argument('--expected-'+key.replace('_', '-')+'-sha256')
    return p


def resolve(a):
    a.step = registry.STEP
    a.checkpoint = a.checkpoint or registry.checkpoint(a.model)
    a.manifest_dir = a.manifest_dir or a.dataset_dir/'manifests/mcq_textmatch_v1'
    a.parquet = a.parquet or a.dataset_dir/'test.parquet'
    a.audio_root = a.audio_root or a.dataset_dir
    a.output_dir = a.output_dir or registry.output(a.model, root=a.output_root)
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    protected = [a.dataset_dir, a.audio_root, a.manifest_dir, a.checkpoint.parent, a.initial_checkpoint.parent,
                 a.evaluation_script.parent]
    if any(a.output_dir == p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('output must be separate from input data/checkpoints/scorer')
    return a


def parse(argv=None):
    return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    values = ['--model', a.model]
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir',
                'dataset_dir', 'manifest_dir', 'parquet', 'audio_root', 'audio_zip',
                'evaluation_script', 'output_dir', *('expected_'+key+'_sha256' for key in BINDINGS)):
        value = getattr(a, key)
        if value is not None:
            values += ['--'+key.replace('_', '-'), str(value)]
    return values


def source_files():
    files = json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    paths = {common.ROOT.parent.parent/n for n in files}
    paths.update(registry.PACKAGE.glob('*.py'))
    paths.update((registry.PACKAGE/'run.sh', registry.PACKAGE/'parent_sources.json',
                  common.ROOT/'run_samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval_3090.sh'))
    return sorted(paths)


def source_identity():
    return common.sha({p.relative_to(common.ROOT.parent.parent).as_posix():
        hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in source_files()})


def verify_parents():
    files = json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    root = common.ROOT.parent.parent
    changed = [name for name, expected in files.items() if not (root/name).is_file() or
        hashlib.sha256((root/name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected]
    if changed:
        raise ValueError('protected sources changed: '+repr(changed))
    return dict(status='PASS', files=len(files))
