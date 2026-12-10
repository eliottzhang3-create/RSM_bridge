"""One exact Loop checkpoint and MMAR; CPU previews import no model libraries."""
import hashlib
from pathlib import Path
from samsone_stage1 import common
from . import config,paths


def parse(argv=None):
    p=common.parser(__doc__);p.add_argument('task',choices=('mmar',))
    p.set_defaults(checkpoint=None,text_model_dir=str(config.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    p.add_argument('--initial-checkpoint',type=Path,default=config.INITIAL)
    p.add_argument('--window-width',type=int,choices=(9,),default=9)
    for name in ('output-root','output-dir','manifest','full-analysis-dir'):p.add_argument('--'+name,type=Path)
    for name,default in dict(metadata_json=config.REMOTE/'data/MMAR/MMAR-meta.json',audio_root=config.REMOTE/'data/MMAR/mmar-audio',
                             evaluation_script=config.REMOTE/'data/MMAR/code/evaluation.py').items():
        p.add_argument('--'+name.replace('_','-'),type=Path,default=default)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv);a.model='loop'
    if a.check_args and a.preflight_only:p.error('choose preview or CPU admission')
    if a.bootstrap_repeats<1:p.error('positive bootstrap repeat count required')
    if (a.checkpoint is not None and a.checkpoint.absolute()!=config.TRAINED.absolute()
            and paths.canonical(a.checkpoint)!=paths.canonical(config.TRAINED)):
        raise ValueError('only specified concat-gate step12789 checkpoint accepted')
    a.checkpoint=config.TRAINED
    a.output_root=a.output_root or config.REMOTE/'outputs/RSmol'/config.namespace()
    a.output_dir=a.output_dir or a.output_root/'loop/mmar'
    a.manifest=a.manifest or config.REMOTE/'data'/config.namespace()/'mmar/manifest.json'
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,Path(paths.canonical(v.expanduser().absolute())))
    for k in ('text_model_dir','whisper_dir'):setattr(a,k,paths.canonical(getattr(a,k)))
    protected=[a.checkpoint.parent,a.initial_checkpoint.parent,a.metadata_json.parent,a.audio_root,a.manifest.parent,config.ROOT]
    if a.full_analysis_dir is not None:protected.append(a.full_analysis_dir)
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from code/model/data/input/Full sources')
    return a


def forwarded(a):
    out=['mmar','--bootstrap-repeats',str(a.bootstrap_repeats)]
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','output_root','output_dir','manifest',
                'metadata_json','audio_root','evaluation_script','full_analysis_dir'):
        v=getattr(a,key)
        if v is not None:out.extend(('--'+key.replace('_','-'),str(v)))
    return out


def source_files():
    from samsone356m_loop_adqa_mmar_analysis.config import source_files as parent
    files=set(parent())|set(config.PACKAGE.glob('*.py'))|set((config.ROOT/'samsone356m_attention_knockout').glob('*.py'))|{config.PACKAGE/'reference_cohort.json',config.PACKAGE/'run.sh',config.ROOT/'run_samsone356m_loop_mmar_attention_knockout_3090.sh'}
    return sorted(files)


def source_inventory():
    return {p.relative_to(config.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_files()}


def source_identity():return common.sha(source_inventory())
