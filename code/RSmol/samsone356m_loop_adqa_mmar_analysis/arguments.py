"""Four isolated one3090 jobs and offline CPU analysis; fixed production cohorts."""
from pathlib import Path
from samsone_stage1 import common
from . import config


def parser(submission=False):
    p = common.parser(__doc__)
    p.set_defaults(checkpoint=None, text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', 'adqa', 'mmar'))
        p.add_argument('--model', choices=('all', *config.MODELS), default='all')
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--dataset', choices=tuple(config.ROWS), required=True)
        p.add_argument('--model', choices=tuple(config.MODELS), required=True)
    p.add_argument('--initial-checkpoint', type=Path, default=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
    for name in ('dataset-dir', 'metadata-json', 'audio-root', 'evaluation-script', 'output-dir', 'native-source-dir'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--no-native-reuse', action='store_true', help='Generate original native answers even if a default source exists.')
    p.add_argument('--check-args', action='store_true')
    for key in config.BINDINGS:
        p.add_argument('--expected-'+key.replace('_','-')+'-sha256')
    return p


def resolve(a):
    if a.model not in config.MODELS:
        raise ValueError('resolve one exact model')
    if (a.checkpoint is not None and a.checkpoint.absolute()!=config.checkpoint(a.model).absolute()
            and config.canonical(a.checkpoint) != str(config.checkpoint(a.model))):
        raise ValueError('this experiment accepts only the two registered step12789 checkpoints')
    a.checkpoint = config.checkpoint(a.model)
    a.benchmark = a.dataset
    a.dataset_dir = a.dataset_dir or common.REMOTE/'data'/('ADQA' if a.dataset == 'adqa' else 'MMAR')
    a.metadata_json = a.metadata_json or a.dataset_dir/('eval.jsonl' if a.dataset == 'adqa' else 'MMAR-meta.json')
    a.audio_root = a.audio_root or (a.dataset_dir if a.dataset == 'adqa' else a.dataset_dir/'mmar-audio')
    if a.dataset == 'adqa' and a.evaluation_script is not None:
        raise ValueError('ADQA uses the existing v3 local scorer')
    if a.dataset == 'mmar':
        a.evaluation_script = a.evaluation_script or a.dataset_dir/'code/evaluation.py'
    a.output_dir = a.output_dir or a.output_root/a.dataset/a.model
    if not a.no_native_reuse:
        a.native_source_dir = a.native_source_dir or config.native_source(a.model, a.dataset)
    elif a.native_source_dir is not None:
        raise ValueError('explicit native source conflicts with --no-native-reuse')
    for k,v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.expanduser().absolute())
    protected = [a.dataset_dir, a.checkpoint.parent, a.initial_checkpoint.parent]
    if a.native_source_dir is not None:
        protected.append(a.native_source_dir)
    if any(a.output_dir == p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('analysis output must be separate from data, checkpoints and native sources')
    return a


def forwarded(a):
    values = ['--dataset', a.dataset, '--model', a.model]
    for key in ('checkpoint', 'initial_checkpoint', 'text_model_dir', 'whisper_dir', 'dataset_dir',
                'metadata_json', 'audio_root', 'evaluation_script', 'output_dir', 'output_root', 'native_source_dir',
                *('expected_'+x+'_sha256' for x in config.BINDINGS)):
        value = getattr(a, key)
        if value is not None:
            values += ['--'+key.replace('_','-'), str(value)]
    if a.no_native_reuse:
        values.append('--no-native-reuse')
    return values
