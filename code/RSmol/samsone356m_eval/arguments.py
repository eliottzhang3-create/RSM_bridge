"""Original full FP32 evaluation protocol, changing only the model identity."""
from pathlib import Path
from samsone_stage1 import common
from samsone_eval import arguments as reference

PACKAGE=Path(__file__).resolve().parent
ROWS=reference.ROWS
NAMESPACE='samsone356m_eval_fp32_v1'


def protocol(dtype='float32'):
    if dtype!='float32':raise ValueError('comparable full evaluation is fixed FP32')
    return dict(reference.protocol(dtype),model='Samsone356M')


def parser(description,*,submission=False):
    p=reference.parser(description,submission=submission)
    p.set_defaults(checkpoint=common.REMOTE/'models/Samsone/samsone_356m_model_bf16.ckpt',
                   text_model_dir=str(PACKAGE/'assets/smollm2-360m'))
    p.add_argument('--reference-root',type=Path,default=common.REMOTE/'outputs/RSmol'/reference.NAMESPACE/'float32',
                   help='Successful original134M FP32 evaluation root, containing mmau/ and mmar/.')
    return p


def resolve(a):
    protocol(a.dtype)
    a.output_dir=a.output_dir or common.REMOTE/'outputs/RSmol'/NAMESPACE/'float32'/a.benchmark
    reference.resolve(a)
    a.reference_root=a.reference_root.expanduser().absolute()
    a.reference_dir=a.reference_root/a.benchmark
    for protected in (a.reference_root,a.checkpoint.parent):
        if a.output_dir==protected or a.output_dir.is_relative_to(protected) or protected.is_relative_to(a.output_dir):
            raise ValueError('new outputs must be separate from reference results and checkpoint directories')
    return a


def parse(argv=None):return resolve(parser(__doc__).parse_args(argv))


def source_identity():
    paths=[*(p for p in PACKAGE.rglob('*') if p.is_file() and p.suffix in ('.py','.json','.sh')),
           common.ROOT/'run_samsone356m_eval_3090.sh']
    return common.sha(dict(reference=reference.source_identity(),
        adaptation={p.relative_to(common.ROOT).as_posix():common.file_sha(p) for p in paths}))
