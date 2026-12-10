"""Dependency-free CLI and portable complete source inventory."""
import hashlib
from pathlib import Path
from samsone_stage1 import common
from samsone356m_attention_knockout.paths import canonical
from . import config


def parse(argv=None):
    p=common.parser(__doc__);p.add_argument('task',choices=('adqa',))
    p.set_defaults(checkpoint=None,text_model_dir=str(config.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    p.add_argument('--initial-checkpoint',type=Path,default=config.INITIAL)
    p.add_argument('--dataset-dir',type=Path,default=config.REMOTE/'data/ADQA')
    for name in ('metadata-json','audio-root','output-dir','manifest'):p.add_argument('--'+name,type=Path)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv)
    if a.checkpoint is not None:p.error('checkpoints are fixed as a Full/Loop pair; omit --checkpoint')
    if a.check_args and a.preflight_only:p.error('choose preview or preflight')
    if a.bootstrap_repeats<1:p.error('positive bootstrap repeats required')
    a.dataset='adqa';a.evaluation_script=None
    a.metadata_json=a.metadata_json or a.dataset_dir/'eval.jsonl'
    a.audio_root=a.audio_root or a.dataset_dir
    a.output_dir=a.output_dir or config.REMOTE/'outputs/RSmol'/config.NAMESPACE/'adqa'
    a.manifest=a.manifest or config.REMOTE/'data'/config.NAMESPACE/'adqa/manifest.json'
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,Path(canonical(v.expanduser().absolute())))
    for k in ('text_model_dir','whisper_dir'):setattr(a,k,canonical(getattr(a,k)))
    protected=[a.initial_checkpoint.parent,a.dataset_dir,a.audio_root,a.manifest.parent,config.ROOT,
               *[config.checkpoint(m).parent for m in config.MODELS]]
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from source/model/input/data directories')
    return a


def forwarded(a):
    out=['adqa','--bootstrap-repeats',str(a.bootstrap_repeats)]
    for key in ('initial_checkpoint','dataset_dir','metadata_json','audio_root','output_dir','manifest','text_model_dir','whisper_dir'):
        out.extend(('--'+key.replace('_','-'),str(getattr(a,key))))
    return out


def source_files():
    from samsone356m_loop_adqa_mmar_analysis.config import source_files as parent
    files=set(parent())|set(config.PACKAGE.glob('*.py'))|{config.PACKAGE/'run.sh',config.ROOT/'run_samsone356m_adqa_state_transfer_4gpu_3090.sh'}
    for name in ('samsone356m_attention_knockout','samsone356m_layer_reversion'):
        files.update((config.ROOT/name).glob('*.py'))
    return sorted(files)


def source_inventory():
    return {p.relative_to(config.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_files()}


def source_identity():return common.sha(source_inventory())
