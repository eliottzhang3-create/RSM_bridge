"""CPU metadata/text/model admission; one GPU submission after success."""
import argparse
import json
from pathlib import Path
import sys
import traceback
from .contract import (DEFAULT_CHECKPOINT,DEFAULT_DATA,DEFAULT_TEXT,RECIPE,
    code_identity,digest,geometry,identity,seal_json,write_json,phase_state)
from .optimization import build_optimizer

def options():
    from samsone_stage1.common import WHISPER_CONFIG_DIR
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=Path(DEFAULT_DATA))
    p.add_argument('--checkpoint',type=Path,default=Path(DEFAULT_CHECKPOINT))
    p.add_argument('--text-model-dir',default=DEFAULT_TEXT)
    p.add_argument('--whisper-dir',default=str(WHISPER_CONFIG_DIR))
    for name in ('output-root','index-cache-root','config-output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--resume-checkpoint',type=Path)
    p.add_argument('--job-memory-gib',type=int,default=256)
    p.add_argument('--stage-workers',type=int,default=4)
    p.add_argument('--loader-workers',type=int,default=4)
    return p

def environment_identity():
    import numpy,torch,torchaudio,transformers,soundfile
    return {'python':sys.version,**{m.__name__:str(m.__version__) for m in (numpy,torch,torchaudio,transformers,soundfile)}}

def prepare(args):
    import torch
    from samsone_stage1.common import offline
    from .initialization import validate_assets
    from .data import build_index,verify_index
    from .model import build
    from .checkpoint import validate
    offline()
    if min(args.stage_workers,args.loader_workers,args.job_memory_gib)<=0:raise ValueError('positive workers/memory required')
    validate_assets(args)
    print('[RePool-Joint4-V2A] sealed S2 metadata/text admission; no audio stat or decode',flush=True)
    index_dir=build_index(args.data_dir,args.text_model_dir,args.index_cache_root)
    index=verify_index(index_dir)
    budget=index['staging']
    needed=budget['known_audio_bytes']+32*1024**3
    if needed>args.job_memory_gib*1024**3:raise ValueError('known raw audio plus32GiB reserve exceeds requested host memory')
    print('[RePool-Joint4-V2A] inherit full step214 model including P2/routers/QK/gamma/dynamic gates; new Adam/RNG/cursor; restart full E1-E4; two two-epoch cycles; P2 phase1 peak6e-5',flush=True)
    model,instance,audit=build(args,torch.device('cpu'))
    init=identity(args.checkpoint)
    if init!=audit['source_identity']:raise ValueError('step214 source changed during initialization')
    if model.context_limit!=index['binding']['context_limit'] or model.context_limit!=8192:
        raise ValueError('native356M/index context mismatch')
    assets={str(p.resolve()):identity(p) for p in [Path(args.text_model_dir)/'config.json',
        Path(args.whisper_dir)/'config.json',Path(args.whisper_dir)/'preprocessor_config.json']}
    contract=dict(recipe=RECIPE,code=code_identity(),geometry=geometry(index['rows']),
        index_seal=index['seal_sha256'],dataset_seal=index['binding']['dataset_seal'],
        initialization=init,assets=assets,
        context_limit=model.context_limit,environment=environment_identity())
    output=args.output_root.resolve();step=0;resume_identity=None
    source_parent=Path(args.checkpoint).resolve().parent
    if source_parent.name=='checkpoints' and source_parent.parent.name=='formal':
        source_outer=source_parent.parent.parent
        if output==source_outer or output.is_relative_to(source_outer):
            raise ValueError('step214 source run must remain read-only; choose a new output root outside it')
    if args.resume_checkpoint:
        resume=args.resume_checkpoint.resolve()
        if resume.parent.parent.parent!=output:raise ValueError('resume requires original outer output root')
        resume_identity=identity(resume)
        saved=torch.load(resume,map_location='cpu',weights_only=True)
        if identity(resume)!=resume_identity:raise ValueError('resume changed while loading')
        step=validate(saved,model,build_optimizer(model,contract['geometry'],saved.get('total_step')),contract)
        if any(int(p.stem.rsplit('-',1)[1])>step for p in resume.parent.glob('model--step-*.ckpt')):
            raise ValueError('resume must select newest complete checkpoint')
    elif output.exists() and any(output.iterdir()):raise ValueError('fresh training requires new empty outer root')
    config=dict(status='READY_FOR_GPU',contract=contract,index_dir=str(index_dir),
        data_dir=str(args.data_dir.resolve()),output_root=str(output),checkpoint=str(args.checkpoint.resolve()),
        text_model_dir=str(Path(args.text_model_dir).resolve()),whisper_dir=str(Path(args.whisper_dir).resolve()),
        resume_checkpoint=str(args.resume_checkpoint.resolve()) if args.resume_checkpoint else None,
        resume_step=step,resume_identity=resume_identity,training_phase=phase_state(step,contract["geometry"]),stage_workers=args.stage_workers,
        loader_workers=args.loader_workers,job_memory_gib=args.job_memory_gib,
        staging_audio_bytes=budget['total_audio_bytes'],staging_unknown_size_files=budget['unknown_size_files'],
        model_audit=audit,trainability=model.audit())
    seal_json(args.config_output,config)
    print(json.dumps({'status':'READY_FOR_GPU','geometry':contract['geometry'],'config':str(args.config_output),
        'audio_stat_decode_audit':'NOT_RUN'}),flush=True)
    return config

def main():
    args=options().parse_args()
    try:prepare(args)
    except Exception:
        write_json(args.config_output.with_suffix('.failed.json'),{'status':'FAILED','traceback':traceback.format_exc()})
        raise

if __name__=='__main__':main()
