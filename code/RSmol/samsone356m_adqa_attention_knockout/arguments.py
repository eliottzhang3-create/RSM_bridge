"""Dependency-light CLI and one immutable model/path binding per GPU job."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_eval import arguments as native
from . import config,paths


def parse(argv=None):
    p=common.parser(__doc__)
    p.add_argument('model',choices=config.MODELS)
    p.add_argument('intervention',choices=config.PATHS)
    p.set_defaults(checkpoint=None,text_model_dir=str(native.PACKAGE/'assets/smollm2-360m'))
    p.add_argument('--initial-checkpoint',type=Path,default=config.INITIAL)
    p.add_argument('--window-width',type=int,choices=(1,9),default=9)
    p.add_argument('--dataset-dir',type=Path,default=config.REMOTE/'data/ADQA')
    p.add_argument('--metadata-json',type=Path)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv);a.task='adqa'
    if a.check_args and a.preflight_only:p.error('choose check-args or preflight-only')
    if a.bootstrap_repeats<1:p.error('positive bootstrap-repeats required')
    a.checkpoint=a.checkpoint or (config.INITIAL if a.model=='original' else config.TRAINED)
    a.metadata_json=a.metadata_json or a.dataset_dir/'eval.jsonl'
    a.output_root=a.output_root or config.REMOTE/'outputs/RSmol'/config.namespace(a.window_width)
    a.output_dir=a.output_dir or a.output_root/a.model/a.intervention
    a.manifest=a.manifest or config.REMOTE/'data'/config.namespace(a.window_width)/'adqa/manifest.json'
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,Path(paths.canonical(value.expanduser().absolute())))
    for key in ('text_model_dir','whisper_dir'):setattr(a,key,paths.canonical(getattr(a,key)))
    protected=(a.checkpoint.parent,a.initial_checkpoint.parent,a.dataset_dir,a.metadata_json.parent,a.manifest.parent)
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from model/data/manifest inputs')
    return a


def forwarded(a):
    out=[a.model,a.intervention,'--window-width',str(a.window_width),'--bootstrap-repeats',str(a.bootstrap_repeats)]
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json',
                'output_root','output_dir','manifest'):
        out.extend(['--'+key.replace('_','-'),str(getattr(a,key))])
    return out


def source_identity():
    # Parent package is reused unchanged for the audited loader dependencies.
    from samsone356m_attention_knockout.arguments import source_identity as parent
    from samsone356m_adqa_eval import data
    sources=[*config.PACKAGE.glob('*.py'),config.PACKAGE/'run.sh',Path(data.__file__),
             config.ROOT/'run_samsone356m_adqa_attention_knockout_3090.sh']
    return common.sha(dict(parent=parent(),experiment={p.relative_to(config.ROOT).as_posix():common.file_sha(p) for p in sources}))
