"""Exact final-checkpoint dispatch and dependency-light command construction."""
import copy
import hashlib
import json
from pathlib import Path
from samsone_stage1 import common

BINDINGS = ('catalog', 'prompts', 'views', 'audio_plan', 'checkpoint', 'assets', 'source')
REGIONS = ('sep1', 'audio', 'sep2', 'question', 'options', 'answer', 'format')
ROUTERS = ('write_pre', 'read_pre', 'write_0', 'read_0', 'write_1', 'read_final')
STEP = 4264


def registration(family, key):
    module = __import__(family + '.registry', fromlist=['MODELS'])
    return dict(copy.deepcopy(module.MODELS[key]), runtime=family + '.runtime', runtime_key=key)


def parser(config, submission=False):
    p = common.parser(config.__doc__)
    p.set_defaults(checkpoint=None, text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target', choices=('all', *config.MODELS, *[k for k in config.TASKS if k not in config.MODELS]))
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--task', choices=config.TASKS, required=True)
    p.add_argument('--initial-checkpoint', type=Path, default=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt')
    p.add_argument('--provenance-checkpoint', type=Path)
    p.add_argument('--dataset-dir', type=Path)
    p.add_argument('--metadata-json', type=Path)
    p.add_argument('--audio-root', type=Path)
    p.add_argument('--parquet', type=Path)
    p.add_argument('--evaluation-script', type=Path)
    p.add_argument('--audio-plan-json', type=Path)
    p.add_argument('--output-root', type=Path, default=common.REMOTE/'outputs/RSmol'/config.NAMESPACE)
    p.add_argument('--check-args', action='store_true')
    p.add_argument('--smoke-rows', type=int, default=0, help='Optional1..5-row GPU smoke, isolated from formal outputs; default0 means all1000.')
    for key in BINDINGS:
        p.add_argument('--expected-'+key.replace('_', '-')+'-sha256')
    return p


def resolve(config, a):
    a.variant, a.audio = config.TASKS[a.task]
    spec = config.MODELS[a.variant]
    a.model, a.benchmark, a.dtype = spec['runtime_key'], config.BENCHMARK, 'float32'
    a.checkpoint = a.checkpoint or common.REMOTE/'outputs/RSmol'/spec['route']/spec['run']/'formal/checkpoints/model--step-4264.ckpt'
    a.provenance_checkpoint = a.provenance_checkpoint or (Path(spec['provenance_checkpoint']) if spec.get('provenance_checkpoint') else None)
    a.dataset_dir = a.dataset_dir or common.REMOTE/'data'/('MMAR' if a.benchmark == 'mmar' else 'MMAU_test_mini')
    a.metadata_json = a.metadata_json or a.dataset_dir/('MMAR-meta.json' if a.benchmark == 'mmar' else 'mmau-test-mini.json')
    a.audio_root = a.audio_root or a.dataset_dir/('mmar-audio' if a.benchmark == 'mmar' else 'test-mini-audios')
    a.parquet = a.parquet or (a.dataset_dir/'test_mini.parquet' if a.benchmark == 'mmau' else None)
    a.evaluation_script = a.evaluation_script or a.dataset_dir/('code/evaluation.py' if a.benchmark == 'mmar' else 'evaluation.py')
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.expanduser().absolute())
    if not 0 <= a.smoke_rows <= 5:
        raise ValueError('--smoke-rows must be0 (formal) or1..5 (isolated smoke)')
    a.output_dir = (a.output_root/('_smoke_'+str(a.smoke_rows)) if a.smoke_rows else a.output_root)/a.task/spec['run']/'step-4264'
    protected = [a.dataset_dir, a.audio_root, a.checkpoint.parent, a.initial_checkpoint.parent, common.ROOT]
    if a.provenance_checkpoint:
        protected.append(a.provenance_checkpoint.parent)
    for source in protected:
        if a.output_root == source or a.output_root.is_relative_to(source) or source.is_relative_to(a.output_root):
            raise ValueError('output overlaps code/data/checkpoints: '+str(source))
    return a


def forwarded(a):
    result = ['--task', a.task]
    for k in ('checkpoint', 'initial_checkpoint', 'provenance_checkpoint', 'text_model_dir', 'whisper_dir',
              'dataset_dir', 'metadata_json', 'audio_root', 'parquet', 'evaluation_script', 'audio_plan_json',
              'output_root', 'smoke_rows', *('expected_'+n+'_sha256' for n in BINDINGS)):
        v = getattr(a, k, None)
        if v is not None:
            result += ['--'+k.replace('_', '-'), str(v)]
    return result


def source_identity(config):
    """Bind new code and the explicitly recorded, LF-normalized inherited sources."""
    document = json.loads((config.PACKAGE/'parent_sources.json').read_text(encoding='utf-8'))
    actual = {}
    for relative, expected in document['files'].items():
        path = common.ROOT.parent.parent/relative
        digest = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if digest != expected:
            raise ValueError('inherited dependency changed: '+relative)
        actual[relative] = digest
    for folder in (config.PACKAGE, Path(__file__).parent):
        for path in sorted(folder.iterdir()):
            if path.suffix in ('.py', '.json', '.sh') and path.name not in ('parent_sources.json', 'LOCAL_VALIDATION.json'):
                actual[folder.name+'/'+path.name] = hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    launcher = config.PACKAGE.parent/('run_'+config.NAME+'_3090.sh')
    actual[launcher.name] = hashlib.sha256(launcher.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    return common.sha(actual)
