"""Fixed MMAR input and original checkpoint; CPU-only preview and portable source identity."""
import hashlib
from pathlib import Path
from samsone_stage1 import common
from samsone356m_attention_knockout.paths import canonical
from . import config


def parse(argv=None):
    p=common.parser(__doc__);p.add_argument('task',choices=('mmar',))
    p.set_defaults(checkpoint=None,text_model_dir=str(config.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    p.add_argument('--initial-checkpoint',type=Path,default=config.INITIAL)
    p.add_argument('--dataset-dir',type=Path,default=config.REMOTE/'data/MMAR')
    for key in ('metadata-json','audio-root','evaluation-script','output-dir','manifest'):p.add_argument('--'+key,type=Path)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv)
    if a.check_args and a.preflight_only:p.error('choose preview or CPU admission')
    if a.bootstrap_repeats<1:p.error('positive bootstrap repeats required')
    if a.checkpoint is not None and canonical(a.checkpoint.absolute())!=canonical(config.TRAINED.absolute()):p.error('only the specified Loop step12789 checkpoint accepted')
    a.checkpoint=config.TRAINED;a.model='l14_25x3_concat_gate'
    a.metadata_json=a.metadata_json or a.dataset_dir/'MMAR-meta.json';a.audio_root=a.audio_root or a.dataset_dir/'mmar-audio'
    a.evaluation_script=a.evaluation_script or a.dataset_dir/'code/evaluation.py'
    a.output_dir=a.output_dir or config.REMOTE/'outputs/RSmol'/config.NAMESPACE/'loop/mmar'
    a.manifest=a.manifest or config.REMOTE/'data'/config.NAMESPACE/'mmar/manifest.json'
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,Path(canonical(v.expanduser().absolute())))
    for k in ('text_model_dir','whisper_dir'):setattr(a,k,canonical(getattr(a,k)))
    protected=[a.dataset_dir,a.audio_root,a.checkpoint.parent,a.initial_checkpoint.parent,a.manifest.parent,config.ROOT]
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):raise ValueError('output must be separate from sources/models/data/manifest')
    return a


def forwarded(a):
    out=['mmar','--bootstrap-repeats',str(a.bootstrap_repeats)]
    for k in ('checkpoint','initial_checkpoint','dataset_dir','metadata_json','audio_root','evaluation_script','output_dir','manifest','text_model_dir','whisper_dir'):
        out.extend(('--'+k.replace('_','-'),str(getattr(a,k))))
    return out


def source_files():
    from samsone356m_adqa_logit_decomposition.arguments import source_files as previous
    return sorted(set(previous())|set(config.PACKAGE.glob('*.py'))|set((config.ROOT/'samsone356m_loop_mmar_attention_knockout').glob('*.py'))|
        {config.PACKAGE/'reference_cohort.json',config.PACKAGE/'run.sh',config.ROOT/'run_samsone356m_mmar_option_gate_3090.sh'})


def source_inventory():
    return {p.relative_to(config.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_files()}


def source_identity():return common.sha(source_inventory())
