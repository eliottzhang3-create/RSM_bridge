"""Keep prior benchmark protocols; checkpoint architecture is a separate identity."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_eval import arguments as native
from samsone356m_adqa_eval import arguments as adqa
from . import registry

BINDINGS = ('catalog', 'native_prompt', 'assets', 'checkpoint', 'source')


def protocol(benchmark, dtype='float32'):
    if dtype != 'float32':
        raise ValueError('fixed FP32 comparison; no precision fallback')
    return adqa.protocol(dtype) if benchmark == 'adqa' else native.protocol(dtype)


def parser(description, submission=False):
    p = common.parser(description)
    p.set_defaults(checkpoint=None, text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', *registry.TARGETS))
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--benchmark', choices=tuple(registry.ROWS), required=True)
        p.add_argument('--step', type=int, choices=tuple(registry.STEPS), required=True)
    p.add_argument('--initial-checkpoint', type=Path, default=registry.RELEASED)
    p.add_argument('--reference-root', type=Path,
                   default=common.REMOTE/'outputs/RSmol/samsone134m_eval_fp32_v1/float32')
    for name in ('dataset-dir', 'metadata-json', 'parquet', 'audio-root', 'evaluation-script', 'output-dir', 'output-root'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--dtype', choices=('float32',), default='float32')
    p.add_argument('--check-args', action='store_true')
    for key in BINDINGS:
        p.add_argument('--expected-'+key.replace('_','-')+'-sha256')
    return p


def resolve(a):
    a.model = registry.KEY
    if (a.step, a.benchmark) not in registry.TARGETS.values():
        raise ValueError('this delivery contains only schema102 step12789 MMAU/MMAR/ADQA')
    a.checkpoint = a.checkpoint or registry.checkpoint(a.step)
    protocol(a.benchmark, a.dtype)
    a.output_dir = a.output_dir or registry.output(a.step, a.benchmark, a.output_root)
    if a.benchmark == 'adqa':
        a.dataset_dir = a.dataset_dir or common.REMOTE/'data/ADQA'
        a.metadata_json = a.metadata_json or a.dataset_dir/'eval.jsonl'
        if a.parquet is not None or a.audio_root is not None or a.evaluation_script is not None:
            raise ValueError('ADQA uses dataset-relative audio_path and existing v3 local scorer')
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
        raise ValueError('output must be separate from assets, checkpoints and reference results')
    return a


def parse(argv=None):
    return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    values = ['--step', str(a.step), '--benchmark', a.benchmark, '--dtype', 'float32']
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir', 'reference_root',
                'dataset_dir', 'metadata_json', 'parquet', 'audio_root', 'evaluation_script', 'output_dir',
                *('expected_'+key+'_sha256' for key in BINDINGS)):
        value = getattr(a, key)
        if value is not None:
            values += ['--'+key.replace('_','-'), str(value)]
    return values


def source_identity():
    # Include actual imported adaptation sources; no old registry is extended.
    paths = [*registry.PACKAGE.glob('*.py'), registry.PACKAGE/'run.sh',
             common.ROOT/'run_samsone356m_logitnorm_lora_stepbias_eval_3090.sh']
    paths += list((common.ROOT/'samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias').glob('*.py'))
    paths += list((common.ROOT/'samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias/assets').rglob('*.json'))
    paths += list((common.ROOT/'samsone356m_adqa_eval').glob('*.py'))
    paths += [common.ROOT/'samsone356m_s2_eval/comparison.py']
    return common.sha(dict(native=native.source_identity(),
        adaptation={p.relative_to(common.ROOT).as_posix():common.file_sha(p) for p in sorted(set(paths))}))
