"""Four independent single-card experiments; dependency-light CLI and identities."""
import hashlib
from pathlib import Path
from samsone_stage1 import common
from . import config,paths


def parse(argv=None):
    p=common.parser(__doc__);p.add_argument('task',choices=('mmar',))
    p.set_defaults(checkpoint=None,text_model_dir=str(config.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    p.add_argument('--initial-checkpoint',type=Path,default=config.INITIAL)
    p.add_argument('--window-width',type=int,choices=(5,9),required=True)
    p.add_argument('--path',choices=config.PATHS,required=True)
    for name in ('output-root','output-dir','manifest'):p.add_argument('--'+name,type=Path)
    for key,value in dict(metadata_json=config.REMOTE/'data/MMAR/MMAR-meta.json',audio_root=config.REMOTE/'data/MMAR/mmar-audio',
        evaluation_script=config.REMOTE/'data/MMAR/code/evaluation.py').items():p.add_argument('--'+key.replace('_','-'),type=Path,default=value)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true');p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args(argv);a.model='hybrid_attn2'
    if a.check_args and a.preflight_only:p.error('choose preview or CPU admission')
    if a.bootstrap_repeats<1:p.error('positive bootstrap repeat count required')
    if (a.checkpoint is not None and a.checkpoint.absolute()!=config.TRAINED.absolute()
            and paths.canonical(a.checkpoint)!=paths.canonical(config.TRAINED)):
        raise ValueError('only registered hybrid_attn2 formal_20261210_013403660379866 step8526 accepted')
    a.checkpoint=config.TRAINED
    custom_root=a.output_root is not None
    a.output_root=a.output_root or config.REMOTE/'outputs/RSmol'/config.namespace(a.window_width)
    a.output_dir=a.output_dir or (a.output_root/f'k{a.window_width}' if custom_root else a.output_root)/'hybrid_attn2/mmar'/a.path
    a.manifest=a.manifest or config.REMOTE/'data'/config.namespace(a.window_width)/'mmar'/a.path/'manifest.json'
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,Path(paths.canonical(value.expanduser().absolute())))
    for key in ('text_model_dir','whisper_dir'):setattr(a,key,paths.canonical(getattr(a,key)))
    protected=(a.checkpoint.parent,a.initial_checkpoint.parent,a.metadata_json.parent,a.audio_root,a.evaluation_script.parent,a.manifest.parent,config.ROOT)
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from model/data/code/manifest sources')
    return a


def forwarded(a):
    values=['mmar','--window-width',str(a.window_width),'--path',a.path,'--bootstrap-repeats',str(a.bootstrap_repeats)]
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','output_root','output_dir','manifest',
                'metadata_json','audio_root','evaluation_script'):
        values.extend(('--'+key.replace('_','-'),str(getattr(a,key))))
    return values


def source_files():
    # Explicit dependency inventory, no generated reports/history in runtime identity.
    files=set(config.PACKAGE.glob('*.py'))|{config.PACKAGE/'run.sh',config.PACKAGE/'reference_cohort.json',
        config.ROOT/'run_samsone356m_hybrid_mmar_attention_knockout_3090.sh'}
    folders=('samsone_stage1','samsone_eval','samsone356m_eval','samsone356m_attention_knockout',
        'samsone356m_layer_reversion','samsone356m_hybrid_attn2_eval','samsone356m_s2_eval',
        'samsone356m_s2_l18_28x2_hybrid_attn2','samsone356m_s2_l18_28x2_attn2_dual_prefix',
        'samsone356m_adqa_eval','mizar_s1_ced_reasonaqa5000_eval','mizar_s3_data_prepare','samsone_s2_data_prepare')
    for folder in folders:
        files.update((config.ROOT/folder).glob('*.py'))
    files.update((config.ROOT/'samsone_stage1/vendor').rglob('*.py'))
    for folder in ('samsone356m_eval/assets','samsone356m_s2_l18_28x2_hybrid_attn2/assets','samsone_stage1/assets'):
        files.update((config.ROOT/folder).rglob('*.json'))
    for folder in ('samsone_stage1','samsone356m_s2_l18_28x2_hybrid_attn2','samsone356m_s2_l18_28x2_attn2_dual_prefix'):
        files.update(config.ROOT/folder/name for name in ('native_template.json','native_sources.json','upstream_assets.json','prune_map.json','upstream_manifest.json') if (config.ROOT/folder/name).is_file())
    files.update(config.ROOT/'scripts'/name for name in ('evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py','evaluate_mmar_5_10x2_5_mesh_mellow.py','audit_mizar_s1_raw_audio.py'))
    return sorted(files)


def source_inventory():
    return {p.relative_to(config.ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_files()}


def source_identity():return common.sha(source_inventory())
