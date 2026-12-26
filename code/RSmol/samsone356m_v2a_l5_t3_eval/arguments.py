"""Existing task protocols, fixed FP32, exact-model task dispatch and source binding."""
import hashlib
import json
from pathlib import Path
from samsone_stage1 import common
from samsone356m_mesh_stage2_from_released_eval.arguments import protocol as legacy_protocol
from samsone356m_mesh_stage2_from_released_mmau_pro_mcq_eval.arguments import protocol as pro_protocol
from . import registry

BINDINGS=('catalog','native_prompt','option_mask','assets','checkpoint','source')


def protocol(benchmark,dtype='float32'):
    if benchmark not in registry.ROWS or dtype!='float32':
        raise ValueError('registered four-task FP32 protocol required')
    value=pro_protocol(benchmark,dtype) if benchmark==registry.BENCHMARK else legacy_protocol(benchmark,dtype)
    value=dict(value,expected_rows=registry.ROWS[benchmark])
    if benchmark==registry.BENCHMARK:value['manifest_seal_sha256']=registry.EXPECTED_SEAL
    if value['seed']!=registry.EVALUATION_SEED:
        raise ValueError('existing evaluation seed must remain1234 for all training seeds')
    return value


def parser(description,submission=False):
    p=common.parser(description)
    p.set_defaults(checkpoint=None,dtype='float32',text_model_dir=str(common.ROOT/'samsone356m_eval/assets/smollm2-360m'))
    if submission:
        p.add_argument('target',choices=('all',*registry.MODELS,*registry.ROWS,*registry.TARGETS))
        p.add_argument('--preflight-only',action='store_true')
    else:
        p.add_argument('--model',choices=tuple(registry.MODELS),required=True)
        p.add_argument('--benchmark',choices=tuple(registry.ROWS),required=True)
    p.add_argument('--initial-checkpoint',type=Path)
    p.add_argument('--preparation-checkpoint',type=Path)
    p.add_argument('--reference-root',type=Path,default=common.REMOTE/'outputs/RSmol/samsone134m_eval_fp32_v1/float32')
    for name in ('dataset-dir','metadata-json','parquet','audio-root','audio-zip','manifest-dir','evaluation-script','output-dir','output-root'):
        p.add_argument('--'+name,type=Path)
    p.add_argument('--check-args',action='store_true')
    for name in BINDINGS:p.add_argument('--expected-'+name.replace('_','-')+'-sha256')
    return p


def resolve(a):
    a.step=registry.MODELS[a.model]['step']
    protocol(a.benchmark)
    a.checkpoint=a.checkpoint or registry.checkpoint(a.model)
    a.initial_checkpoint=a.initial_checkpoint or registry.initial(a.model)
    if a.model==registry.L5:
        a.preparation_checkpoint=a.preparation_checkpoint or a.checkpoint.parent.parent.parent/'preparation/checkpoints/model--step-214.ckpt'
    elif a.preparation_checkpoint is not None:raise ValueError('T3 uses original504 source; no own preparation override')
    a.output_dir=a.output_dir or registry.output(a.model,a.benchmark,a.output_root)
    if a.benchmark==registry.BENCHMARK:
        a.dataset_dir=a.dataset_dir or common.REMOTE/'data/MMAUpro'
        a.manifest_dir=a.manifest_dir or a.dataset_dir/'manifests/mcq_textmatch_v1'
        a.parquet=a.parquet or a.dataset_dir/'test.parquet'
        a.audio_root=a.audio_root or a.dataset_dir
        a.evaluation_script=a.evaluation_script or common.REMOTE/'data/MMAR/code/evaluation.py'
        if a.metadata_json is not None:raise ValueError('MMAU-Pro metadata comes from sealed manifest')
    else:
        if a.manifest_dir is not None or a.audio_zip is not None:raise ValueError('manifest-dir/audio-zip only apply to MMAU-Pro')
        if a.benchmark=='adqa':
            a.dataset_dir=a.dataset_dir or common.REMOTE/'data/ADQA'
            a.metadata_json=a.metadata_json or a.dataset_dir/'eval.jsonl'
            if any(getattr(a,n) is not None for n in ('parquet','audio_root','evaluation_script')):
                raise ValueError('ADQA uses existing relative audio_path and v3 local scorer')
        else:
            from samsone_eval.arguments import resolve as original_resolve
            original_resolve(a)
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.expanduser().absolute())
    a.reference_dir=a.reference_root/a.benchmark
    protected=[a.dataset_dir,a.checkpoint.parent,a.initial_checkpoint.parent,a.reference_root]
    for checkpoint in (a.checkpoint,a.initial_checkpoint,a.preparation_checkpoint):
        if checkpoint is None:continue
        if checkpoint.parent.name=='checkpoints' and checkpoint.parent.parent.name in ('formal','preparation'):
            protected.append(checkpoint.parent.parent.parent)
    if a.preparation_checkpoint is not None:protected.append(a.preparation_checkpoint.parent)
    protected.extend(p for p in (a.audio_root,a.manifest_dir) if p is not None)
    if a.evaluation_script is not None:protected.append(a.evaluation_script.parent)
    if any(a.output_dir==p or a.output_dir.is_relative_to(p) or p.is_relative_to(a.output_dir) for p in protected):
        raise ValueError('output must be separate from input datasets/checkpoints/scorer/reference')
    return a


def parse(argv=None):return resolve(parser(__doc__).parse_args(argv))


def forwarded(a):
    result=['--model',a.model,'--benchmark',a.benchmark]
    for key in ('checkpoint','initial_checkpoint','preparation_checkpoint','text_model_dir','whisper_dir','reference_root','dataset_dir',
                'metadata_json','parquet','audio_root','audio_zip','manifest_dir','evaluation_script','output_dir',
                *('expected_'+name+'_sha256' for name in BINDINGS)):
        value=getattr(a,key)
        if value is not None:result+=['--'+key.replace('_','-'),str(value)]
    return result


def parent_files():
    files={}
    for name in ('parent_sources.json','reader_sources.json'):
        for key,value in json.loads((registry.PACKAGE/name).read_text(encoding='utf-8'))['files'].items():
            if key in files and files[key]!=value:raise ValueError('conflicting dependency snapshots: '+key)
            files[key]=value
    return files


def source_files():
    files=parent_files()
    paths={common.ROOT.parent.parent/n for n in files}
    paths.update(registry.PACKAGE.glob('*.py'))
    paths.update(registry.PACKAGE/n for n in ('contracts.json','reader_sources.json','source_contract_504_step214.json'))
    paths.update((registry.PACKAGE/'run.sh',registry.PACKAGE/'parent_sources.json',common.ROOT/'run_samsone356m_v2a_l5_t3_eval_3090.sh'))
    return sorted(paths)


def source_identity():
    return common.sha({p.relative_to(common.ROOT.parent.parent).as_posix():hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest() for p in source_files()})


def verify_parents():
    files=parent_files()
    root=common.ROOT.parent.parent
    changed=[name for name,want in files.items() if not (root/name).is_file() or hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=want]
    if changed:raise ValueError('protected old source changed: '+repr(changed))
    return dict(status='PASS',files=len(files))
