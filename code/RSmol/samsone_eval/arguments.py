"""Fixed full-benchmark settings; no changes to stage-one inference."""
from pathlib import Path

from samsone_stage1 import common

PACKAGE = Path(__file__).resolve().parent
ROWS = 1000
NAMESPACE = 'samsone134m_eval_fp32_v1'


def protocol(dtype='float32'):
    value = common.protocol(dtype)
    value.update(official_scoring='original_dataset_evaluation_py_raw_generated_text',
                 expected_rows=ROWS, training='NOT_IMPLEMENTED',
                 failed_rows='stop_and_resume_no_skips', batch_size=1)
    return value


def parser(description, *, submission=False):
    p = common.parser(description)
    if submission:
        p.add_argument('target', choices=('all', 'mmau', 'mmar'))
        p.add_argument('--output-root', type=Path)
        p.add_argument('--preflight-only', action='store_true')
    else:
        p.add_argument('--benchmark', choices=('mmau', 'mmar'), required=True)
    for name in ('dataset-dir', 'metadata-json', 'parquet', 'audio-root', 'output-dir', 'evaluation-script'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    p.add_argument('--check-args', action='store_true')
    return p


def resolve(args):
    mmau = args.benchmark == 'mmau'
    args.dataset_dir = args.dataset_dir or common.REMOTE/('data/MMAU_test_mini' if mmau else 'data/MMAR')
    args.metadata_json = args.metadata_json or args.dataset_dir/('mmau-test-mini.json' if mmau else 'MMAR-meta.json')
    args.parquet = (args.parquet or args.dataset_dir/'test_mini.parquet') if mmau else None
    args.audio_root = args.audio_root or args.dataset_dir/('test-mini-audios' if mmau else 'mmar-audio')
    args.evaluation_script = args.evaluation_script or args.dataset_dir/('evaluation.py' if mmau else 'code/evaluation.py')
    args.output_dir = args.output_dir or common.REMOTE/'outputs/RSmol'/NAMESPACE/args.dtype/args.benchmark
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.expanduser().absolute())
    return args


def source_identity():
    from samsone_stage1.dataset import helpers
    from mizar_s1_ced_reasonaqa5000_eval import storage
    modules = [*helpers(), storage]
    files = {p.relative_to(PACKAGE).as_posix(): common.file_sha(p)
             for p in sorted(PACKAGE.rglob('*')) if p.is_file() and p.suffix in ('.py', '.json', '.sh')}
    return common.sha(dict(evaluator=files, stage1=common.source_identity(),
                           shared={Path(m.__file__).name: common.file_sha(m.__file__) for m in modules}))
