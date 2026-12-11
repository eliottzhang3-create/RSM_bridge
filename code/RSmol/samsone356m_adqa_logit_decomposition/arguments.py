"""No-model preview, fixed single-3090 arguments and complete portable source identity."""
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
    for key in ('metadata-json','audio-root','output-dir','manifest'):p.add_argument('--'+key,type=Path)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv)
    if a.check_args and a.preflight_only:p.error('choose preview or CPU admission')
    if a.bootstrap_repeats<1:p.error('positive bootstrap repeats required')
    if a.checkpoint is not None and canonical(a.checkpoint.absolute())!=canonical(config.checkpoint().absolute()):
        p.error('only the specified Loop step12789 checkpoint is accepted')
    a.checkpoint=config.checkpoint();a.model='l14_25x3_concat_gate';a.dataset='adqa';a.evaluation_script=None
    a.metadata_json=a.metadata_json or a.dataset_dir/'eval.jsonl';a.audio_root=a.audio_root or a.dataset_dir
    a.output_dir=a.output_dir or config.REMOTE/'outputs/RSmol'/config.NAMESPACE/'adqa/loop'
    a.manifest=a.manifest or config.REMOTE/'data'/config.NAMESPACE/'adqa/manifest.json'
    for k,v in vars(a).items():
        if isinstance(v,Path):setattr(a,k,Path(canonical(v.expanduser().absolute())))
    for k in ('text_model_dir','whisper_dir'):setattr(a,k,canonical(getattr(a,k)))
    protected=[a.dataset_dir,a.audio_root,a.checkpoint.parent,a.initial_checkpoint.parent,a.manifest.parent,config.ROOT]
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from source/model/data/input directories')
    return a


def forwarded(a):
    result=['adqa','--bootstrap-repeats',str(a.bootstrap_repeats)]
    for k in ('checkpoint','initial_checkpoint','dataset_dir','metadata_json','audio_root','output_dir','manifest','text_model_dir','whisper_dir'):
        result.extend(('--'+k.replace('_','-'),str(getattr(a,k))))
    return result


def source_files():
    from samsone356m_adqa_state_transfer.arguments import source_files as previous
    return sorted(set(previous())|set(config.PACKAGE.glob('*.py'))|{config.PACKAGE/'run.sh',config.ROOT/'run_samsone356m_adqa_logit_decomposition_3090.sh'})


def source_inventory():
    return {p.relative_to(config.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_files()}


def source_identity():return common.sha(source_inventory())
