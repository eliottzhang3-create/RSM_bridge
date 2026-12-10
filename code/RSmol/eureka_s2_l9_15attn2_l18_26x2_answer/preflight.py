"""CPU-only native Eureka/S2 admission, before one eight-3090 submission."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import traceback
from .contract import (DEFAULT_MODEL,DEFAULT_DATA,RECIPE,LR_GROUPS,code_identity,digest,
    geometry,lr_at,seal_json,write_json)


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir',type=Path,default=Path(DEFAULT_MODEL))
    p.add_argument('--data-dir',type=Path,default=Path(DEFAULT_DATA))
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--index-cache-root',type=Path,required=True)
    p.add_argument('--resume-checkpoint',type=Path)
    p.add_argument('--config-output',type=Path,required=True)
    p.add_argument('--audio-read-mode',choices=('shared','stage'),default='shared')
    p.add_argument('--stage-workers',type=int,default=4)
    p.add_argument('--loader-workers',type=int,default=4)
    return p


def environment_identity():
    import numpy,torch,torchaudio,transformers,soundfile
    if transformers.__version__ != '4.57.6':
        raise RuntimeError('use the Eureka environment with transformers==4.57.6')
    return dict(python=sys.version,**{m.__name__:str(m.__version__) for m in
                (numpy,torch,torchaudio,transformers,soundfile)})


def build_optimizer(model,g):
    import torch
    from .model import parameter_group
    parameters = {name:[] for name in LR_GROUPS}
    for name,p in model.named_parameters():
        role = parameter_group(name)
        if p.requires_grad:
            if role == 'frozen' or p.dtype != torch.float32:
                raise ValueError(f'optimizer requires only new FP32 parameters: {name}')
            parameters[role].append(p)
        elif role != 'frozen':
            raise ValueError(f'new parameter unexpectedly frozen: {name}')
    if any(not values for values in parameters.values()):
        raise ValueError('both matrix and new norm/gate groups must be nonempty')
    groups = [dict(params=parameters[name],lr_group=name,lr=lr_at(0,g,name),**limits)
              for name,limits in LR_GROUPS.items()]
    ids = [id(p) for g in groups for p in g['params']]
    if len(ids) != len(set(ids)) or set(ids)&model._original_parameter_ids:
        raise ValueError('optimizer contains duplicate/original parameters')
    if set(ids) != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError('optimizer omitted new parameters')
    return torch.optim.AdamW(groups,lr=lr_at(0,g),betas=(.9,.999),eps=1e-8,
        weight_decay=.01,amsgrad=False,maximize=False,foreach=None,capturable=False,
        differentiable=False,fused=None)


def prepare(args):
    import torch
    from eureka_audio import common
    from .data import build_index,verify_index
    from .model import build
    from .checkpoint import validate
    common.offline()
    env = environment_identity()
    if args.stage_workers <= 0 or args.loader_workers <= 0:
        raise ValueError('positive worker counts required')
    output = args.output_root.resolve()
    protected = [args.model_dir.resolve(),args.data_dir.resolve()]
    if any(output == x or output.is_relative_to(x) or x.is_relative_to(output) for x in protected):
        raise ValueError('training output must be separate from original model/data')
    print('[eureka-ft] validating sealed S2; rebuilding native nonthinking text index; no audio decoding',flush=True)
    index_dir = build_index(args.data_dir,args.model_dir,args.index_cache_root)
    index = verify_index(index_dir)
    print('[eureka-ft] strict complete Eureka BF16 load on CPU; all original parameters frozen',flush=True)
    model,instance,audit = build(args,torch.device('cpu'))
    contract = dict(recipe=RECIPE,code=code_identity(),geometry=geometry(index['rows']),
        index_seal=index['seal_sha256'],dataset_seal=index['binding']['dataset_seal'],
        initialization={k:audit[k] for k in ('small_files','shards','hf_revision')},environment=env)
    step = 0
    if args.resume_checkpoint:
        resume = args.resume_checkpoint.resolve()
        if resume.parent.parent.parent != output:
            raise ValueError('resume requires the original outer output root')
        saved = torch.load(resume,map_location='cpu',weights_only=True)
        step = validate(saved,model,build_optimizer(model,contract['geometry']),contract)
        if any(int(p.stem.rsplit('-',1)[1]) > step for p in resume.parent.glob('model--step-*.ckpt')):
            raise ValueError('a newer complete checkpoint exists; resume from the newest')
    elif output.exists() and any(output.iterdir()):
        raise ValueError('fresh training requires a new empty output root')
    config = dict(status='READY_FOR_GPU',contract=contract,index_dir=str(index_dir),
        data_dir=str(args.data_dir.resolve()),model_dir=str(args.model_dir.resolve()),output_root=str(output),
        resume_checkpoint=str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
        resume_step=step,stage_workers=args.stage_workers,loader_workers=args.loader_workers,
        audio_read_mode=args.audio_read_mode,model_audit=audit,trainability=model.audit())
    seal_json(args.config_output,config)
    print(json.dumps(dict(status='READY_FOR_GPU',geometry=contract['geometry'],config=str(args.config_output),
        resume_step=step,precision='bfloat16_mixed',audio_decode_audit='NOT_RUN')),flush=True)
    return config


def main():
    args = options().parse_args()
    try:
        prepare(args)
    except Exception:
        write_json(args.config_output.with_suffix('.failed.json'),dict(status='FAILED',traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
