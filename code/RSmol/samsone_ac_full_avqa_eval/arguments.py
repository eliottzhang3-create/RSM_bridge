"""Keep the original FP32 benchmark protocol; select model separately."""
from pathlib import Path
from samsone_stage1 import common
from samsone_eval import arguments as reference
from . import registry

ROWS=reference.ROWS
protocol=reference.protocol


def parser(description,submission=False):
    p=reference.parser(description,submission=submission)
    p.set_defaults(checkpoint=None)
    p.add_argument('--model',choices=(*registry.MODELS,'all') if submission else tuple(registry.MODELS),
                   default='all' if submission else None,required=not submission)
    p.add_argument('--initial-checkpoint',type=Path,default=common.REMOTE/'models/Samsone/samsone_134m_model_bf16.ckpt')
    p.add_argument('--reference-root',type=Path,default=common.REMOTE/'outputs/RSmol'/reference.NAMESPACE/'float32',
                   help='Previously successful original Samsone outputs, containing mmau/ and mmar/.')
    return p


def resolve(a):
    if a.dtype!='float32':raise ValueError('comparison with the original evaluation requires float32; no BF16 fallback')
    if a.model not in registry.MODELS:raise ValueError('resolve exactly one model')
    a.checkpoint=a.checkpoint or registry.checkpoint(a.model)
    a.output_dir=a.output_dir or registry.output(a.model,a.benchmark,getattr(a,'output_root',None))
    reference.resolve(a)
    a.reference_dir=a.reference_root/a.benchmark
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.expanduser().absolute())
    # Evaluation must not claim, truncate, or overwrite any prior result/model.
    protected=(a.reference_root,a.checkpoint.parent,a.initial_checkpoint.parent)
    if any(a.output_dir==p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('new evaluation outputs must be separate from original results and checkpoint directories')
    return a


def parse(argv=None):return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    out=['--model',a.model,'--benchmark',a.benchmark,'--dtype','float32']
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','dataset_dir','metadata_json',
                'parquet','audio_root','output_dir','evaluation_script','reference_root'):
        value=getattr(a,key)
        if value is not None:out+=['--'+key.replace('_','-'),str(value)]
    return out


def source_identity(model):
    paths=[*registry.PACKAGE.glob('*.py'),registry.PACKAGE/'run.sh',registry.ROOT/'run_samsone_ac_full_avqa_eval_4090.sh']
    package=registry.ROOT/registry.MODELS[model]['package']
    paths += [package/'model.py',package/'contract.py']
    if model!='full':paths.append(package/'recurrent.py')
    return common.sha(dict(reference=reference.source_identity(),
                           adaptation={p.relative_to(registry.ROOT).as_posix():common.file_sha(p) for p in paths}))
