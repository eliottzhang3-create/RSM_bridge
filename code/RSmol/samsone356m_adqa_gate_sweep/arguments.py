"""One ADQA cohort, one exact checkpoint, no historical-output dependency."""
from pathlib import Path
from samsone_stage1 import common
from . import config


def parser(submission=False):
    p = common.parser(__doc__)
    p.set_defaults(checkpoint=None, text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('adqa',))
        p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--initial-checkpoint', type=Path, default=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
    for key in ('dataset-dir', 'metadata-json', 'audio-root', 'output-dir'):
        p.add_argument('--'+key, type=Path)
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--check-args', action='store_true')
    for key in config.BINDINGS:
        p.add_argument('--expected-'+key.replace('_', '-')+'-sha256')
    return p


def resolve(a):
    if (a.checkpoint is not None and a.checkpoint.absolute()!=config.checkpoint().absolute()
            and config.canonical(a.checkpoint) != config.canonical(config.checkpoint())):
        raise ValueError('only the specified Loop step12789 checkpoint is accepted')
    a.checkpoint=config.checkpoint();a.dataset='adqa';a.benchmark='adqa';a.model='loop';a.evaluation_script=None
    a.dataset_dir=a.dataset_dir or common.REMOTE/'data/ADQA'
    a.metadata_json=a.metadata_json or a.dataset_dir/'eval.jsonl'
    a.audio_root=a.audio_root or a.dataset_dir
    a.output_dir=a.output_dir or a.output_root/'adqa/loop'
    for k,v in vars(a).items():
        if isinstance(v, Path):setattr(a,k,v.expanduser().absolute())
    # Reused ADQA reader resolves dataset-relative paths against dataset_dir.
    if a.audio_root.resolve()!=a.dataset_dir.resolve():
        raise ValueError('ADQA audio_root must be dataset_dir (eval_audios/... relative paths)')
    protected=(a.dataset_dir,a.checkpoint.parent,a.initial_checkpoint.parent,common.ROOT)
    if any(a.output_dir==p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('output must be separate from code, data and checkpoints')
    return a


def forwarded(a):
    values=[]
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json',
                'audio_root','output_dir','output_root',*('expected_'+x+'_sha256' for x in config.BINDINGS)):
        value=getattr(a,key)
        if value is not None:values.extend(('--'+key.replace('_','-'),str(value)))
    return values
