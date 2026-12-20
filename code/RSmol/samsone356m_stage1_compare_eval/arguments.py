"""Established input/scoring policy with explicit FP32 full-prefix generation."""
import hashlib
import json
from pathlib import Path
from samsone_stage1 import common
from samsone356m_eval import arguments as native
from samsone356m_adqa_eval import arguments as adqa
from . import registry

BINDINGS = ('catalog', 'native_prompt', 'assets', 'checkpoint', 'source')


def protocol(benchmark, dtype='float32'):
    if dtype != 'float32':
        raise ValueError('comparison is fixed FP32')
    value = dict(adqa.protocol(dtype) if benchmark == 'adqa' else native.protocol(dtype))
    value.update(generation='explicit_greedy_full_prefix', use_cache=False, seed=1234,
                 tf32=False, autocast=False, batch_size=1, expected_rows=registry.ROWS[benchmark],
                 training='NOT_RUN', memory_reset='per_full_forward',
                 audio_encoding='once_per_question', max_new_tokens=100)
    return value


def parser(description, submission=False):
    p = common.parser(description)
    p.set_defaults(checkpoint=None, text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', *registry.MODELS, *registry.ROWS, *registry.TARGETS))
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--model', choices=tuple(registry.MODELS), required=True)
        p.add_argument('--benchmark', choices=tuple(registry.ROWS), required=True)
    p.add_argument('--initial-checkpoint', type=Path, default=registry.RELEASED)
    p.add_argument('--reference-root', type=Path,
                   default=common.REMOTE/'outputs/RSmol/samsone134m_eval_fp32_v1/float32')
    for name in ('dataset-dir', 'metadata-json', 'parquet', 'audio-root', 'evaluation-script', 'output-dir', 'output-root'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--dtype', choices=('float32',), default='float32')
    p.add_argument('--check-args', action='store_true')
    for key in BINDINGS:
        p.add_argument('--expected-'+key.replace('_', '-')+'-sha256')
    return p


def resolve(a):
    a.step = registry.STEP
    protocol(a.benchmark, a.dtype)
    a.checkpoint = a.checkpoint or registry.checkpoint(a.model)
    a.output_dir = a.output_dir or registry.output(a.model, a.benchmark, a.output_root)
    if a.benchmark == 'adqa':
        a.dataset_dir = a.dataset_dir or common.REMOTE/'data/ADQA'
        a.metadata_json = a.metadata_json or a.dataset_dir/'eval.jsonl'
        if any(getattr(a, n) is not None for n in ('parquet', 'audio_root', 'evaluation_script')):
            raise ValueError('ADQA uses dataset-relative audio_path and the existing v3 local scorer')
    else:
        from samsone_eval.arguments import resolve as resolve_data
        resolve_data(a)
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.expanduser().absolute())
    a.reference_dir = a.reference_root/a.benchmark
    protected = [a.dataset_dir, a.checkpoint.parent, a.initial_checkpoint.parent, a.reference_root]
    if a.audio_root is not None:
        protected.append(a.audio_root)
    if any(a.output_dir == p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('output must be separate from datasets, checkpoints and reference results')
    return a


def parse(argv=None):
    return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    values = ['--model', a.model, '--benchmark', a.benchmark, '--dtype', 'float32']
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir', 'reference_root',
                'dataset_dir', 'metadata_json', 'parquet', 'audio_root', 'evaluation_script', 'output_dir',
                *('expected_'+key+'_sha256' for key in BINDINGS)):
        value = getattr(a, key)
        if value is not None:
            values += ['--'+key.replace('_', '-'), str(value)]
    return values


def source_files():
    protected = json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    files = {common.ROOT.parent.parent/n for n in protected}
    files.update(registry.PACKAGE.glob('*.py'))
    files.update((registry.PACKAGE/'run.sh', registry.PACKAGE/'parent_sources.json',
                  common.ROOT/'run_samsone356m_stage1_compare_eval_3090.sh'))
    return sorted(files)


def source_identity():
    return common.sha({p.relative_to(common.ROOT.parent.parent).as_posix():
        hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in source_files()})


def verify_parents():
    files = json.loads((registry.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))['files']
    root = common.ROOT.parent.parent
    changed = [n for n, expected in files.items() if not (root/n).is_file() or
               hashlib.sha256((root/n).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != expected]
    if changed:
        raise ValueError('protected parent sources changed: '+repr(changed))
    return dict(status='PASS', files=len(files))
