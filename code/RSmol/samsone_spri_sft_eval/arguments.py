"""Established full-benchmark protocol; explicit loop/nonloop checkpoint identity."""
from pathlib import Path
from samsone_stage1 import common
from samsone_eval import arguments as native
from samsone356m_adqa_eval import arguments as adqa
from . import registry

BINDINGS = ('catalog', 'native_prompt', 'assets', 'checkpoint', 'source')


def protocol(benchmark, dtype='float32'):
    if dtype != 'float32': raise ValueError('fixed FP32 comparison; no precision fallback')
    return dict(adqa.protocol(dtype),model='Samsone134M') if benchmark == 'adqa' else native.protocol(dtype)


def parser(description, submission=False):
    p = common.parser(description); p.set_defaults(checkpoint=None)
    if submission:
        p.add_argument('target',choices=('all',*registry.MODELS,*registry.TARGETS))
        p.add_argument('--preflight-only',action='store_true')
    else:
        p.add_argument('--model',choices=tuple(registry.MODELS),required=True)
        p.add_argument('--benchmark',choices=tuple(registry.ROWS),required=True)
        p.add_argument('--step',type=int,choices=(registry.STEP,),default=registry.STEP)
    p.add_argument('--initial-checkpoint',type=Path,default=registry.RELEASED)
    p.add_argument('--reference-root',type=Path,
                   default=common.REMOTE/'outputs/RSmol/samsone134m_eval_fp32_v1/float32')
    for name in ('dataset-dir','metadata-json','parquet','audio-root','evaluation-script','output-dir','output-root'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--dtype',choices=('float32',),default='float32')
    p.add_argument('--check-args',action='store_true')
    for name in BINDINGS: p.add_argument('--expected-'+name.replace('_','-')+'-sha256')
    return p


def resolve(a):
    if a.model not in registry.MODELS or a.step != registry.STEP or a.benchmark not in registry.ROWS:
        raise ValueError('requires registered loop/nonloop SFT step4264 and full benchmark')
    a.checkpoint = a.checkpoint or registry.checkpoint(a.model)
    a.output_dir = a.output_dir or registry.output(a.model,a.benchmark,a.output_root)
    protocol(a.benchmark,a.dtype)
    if a.benchmark == 'adqa':
        a.dataset_dir = a.dataset_dir or common.REMOTE/'data/ADQA'
        a.metadata_json = a.metadata_json or a.dataset_dir/'eval.jsonl'
        if any(getattr(a,name) is not None for name in ('parquet','audio_root','evaluation_script')):
            raise ValueError('ADQA uses dataset-relative audio and existing v3 local scorer')
    else:
        from samsone_eval.arguments import resolve as resolve_data
        resolve_data(a)
    for key,value in vars(a).items():
        if isinstance(value,Path): setattr(a,key,value.expanduser().absolute())
    a.reference_dir = a.reference_root/a.benchmark
    protected = [a.dataset_dir,a.checkpoint.parent,a.initial_checkpoint.parent,a.reference_root]
    protected.extend(registry.checkpoint(model).absolute().parent.parent.parent for model in registry.MODELS)
    if a.audio_root is not None: protected.append(a.audio_root)
    if any(a.output_dir == p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('output must be separate from data, both training runs, assets and reference results')
    return a


def parse(argv=None): return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    values = ['--model',a.model,'--step',str(a.step),'--benchmark',a.benchmark,'--dtype','float32']
    for key in ('checkpoint','initial_checkpoint','text_model_dir','whisper_dir','reference_root',
                'dataset_dir','metadata_json','parquet','audio_root','evaluation_script','output_dir',
                *('expected_'+name+'_sha256' for name in BINDINGS)):
        value = getattr(a,key)
        if value is not None: values += ['--'+key.replace('_','-'),str(value)]
    return values


def source_identity():
    paths = [*registry.PACKAGE.glob('*.py'),registry.PACKAGE/'run.sh',registry.PACKAGE/'parent_sources.json',
             common.ROOT/'run_samsone_spri_sft_eval_3090.sh']
    for name in ('samsone_spri_loop_sft','samsone_spri_nonloop_sft','samsone_spri_stage1_data_prepare',
                 'samsone_s2_data_prepare','mizar_s3_data_prepare','samsone356m_adqa_eval'):
        paths.extend((common.ROOT/name).glob('*.py'))
    paths.append(common.ROOT/'samsone356m_eval/arguments.py')
    return common.sha(dict(native=native.source_identity(),adaptation={
        p.relative_to(common.ROOT).as_posix():common.file_sha(p) for p in sorted(set(paths))}))
