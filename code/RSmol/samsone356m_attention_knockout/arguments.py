"""Shared commands; previews and CPU analysis never import model libraries."""
from pathlib import Path
from samsone_stage1 import common
from samsone356m_eval import arguments as native
from . import config,paths


def parse(argv=None):
    p = common.parser(__doc__)
    p.add_argument('model', choices=config.MODELS)
    p.add_argument('task', choices=config.TASKS)
    p.set_defaults(checkpoint=None, text_model_dir=str(native.PACKAGE/'assets/smollm2-360m'))
    p.add_argument('--initial-checkpoint',type=Path,default=config.INITIAL)
    p.add_argument('--window-width',type=int,choices=(1,9),default=9)
    p.add_argument('--output-root',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--manifest',type=Path,help='Independent frozen knockout input manifest, outside output.')
    defaults = dict(metadata_json=config.REMOTE/'data/MMAR/MMAR-meta.json',
                    audio_root=config.REMOTE/'data/MMAR/mmar-audio',
                    evaluation_script=config.REMOTE/'data/MMAR/code/evaluation.py',
                    source_manifest=config.REMOTE/'data/reasonaqa/test_close_ended_sample5000_seed1234_v1/manifest.json',
                    test_json=config.REMOTE/'data/reasonaqa/test.json',
                    audiocaps_root=config.REMOTE/'data/audiocaps_v2',
                    clotho_root=config.REMOTE/'data/clotho_v2_1',
                    clotho_aqa_root=config.REMOTE/'data/clotho_aqa_audio/audio_files',
                    audio_manifest=config.REMOTE/'data/reasonaqa/mizar_tracing_pool5000_letters_eot_v1/manifest.json')
    for key,value in defaults.items():
        p.add_argument('--'+key.replace('_','-'),type=Path,default=value)
    p.add_argument('--bootstrap-repeats',type=int,default=10000)
    p.add_argument('--check-args',action='store_true')
    p.add_argument('--preflight-only',action='store_true')
    a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose check-args or preflight-only')
    if a.bootstrap_repeats < 1:
        p.error('bootstrap-repeats must be positive')
    a.checkpoint = a.checkpoint or (config.INITIAL if a.model=='original' else config.TRAINED)
    a.output_root = a.output_root or config.REMOTE/'outputs/RSmol'/config.namespace(a.window_width)
    a.output_dir = a.output_dir or a.output_root/a.model/a.task
    a.manifest = a.manifest or config.REMOTE/'data'/config.namespace(a.window_width)/a.task/'manifest.json'
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,Path(paths.canonical(value.expanduser().absolute())))
    for key in ('text_model_dir','whisper_dir'):setattr(a,key,paths.canonical(getattr(a,key)))
    protected=(a.checkpoint.parent,a.initial_checkpoint.parent,a.metadata_json.parent,a.source_manifest.parent,
               a.audio_root,a.audiocaps_root,a.clotho_root,a.manifest.parent)
    if any(a.output_dir==d or a.output_dir.is_relative_to(d) or d.is_relative_to(a.output_dir) for d in protected):
        raise ValueError('output must be separate from model/data/manifest inputs')
    return a


def forwarded(a):
    out=[a.model,a.task,'--window-width',str(a.window_width),'--bootstrap-repeats',str(a.bootstrap_repeats)]
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','output_root','output_dir','manifest',
                'metadata_json','audio_root','evaluation_script','source_manifest','test_json',
                'audiocaps_root','clotho_root','clotho_aqa_root','audio_manifest'):
        out.extend(['--'+key.replace('_','-'),str(getattr(a,key))])
    return out


def source_identity():
    from samsone356m_s2_eval.arguments import source_identity as reference
    paths=[*config.PACKAGE.glob('*.py'),config.PACKAGE/'run.sh',
           config.ROOT/'run_samsone356m_attention_knockout_4gpu_3090.sh',
           config.ROOT/'run_samsone356m_attention_knockout_8gpu_3090.sh']
    from mizar_s1_ced_reasonaqa5000_eval import sample,dataset,storage
    from mizar_layer_pair_search import data
    paths += [Path(m.__file__) for m in (sample,dataset,storage,data)]
    from samsone356m_layer_reversion import admission,worker
    paths += [Path(m.__file__) for m in (admission,worker)]
    return common.sha(dict(reference=reference('full'),experiment={
        p.relative_to(config.ROOT).as_posix():common.file_sha(p) for p in paths}))
