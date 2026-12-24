"""Probe full training and real checkpoint publication; restore all state."""
import gc
from pathlib import Path
import tempfile
import torch
import torch.distributed as dist
from . import checkpoint
from .checkpoint import rng_state,restore_rng
from .model import frozen_digest
from .data import collate
from .contract import phase_state
from .optimization import set_lrs,optimizer_update

def cpu_copy(v):
    if torch.is_tensor(v):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu_copy(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_copy(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_copy(x) for x in v)
    return v

def node_smoke(ddp,dataset,tokenizer,g,device,collective,optimizer,step,*,contract,checkpoint_root):
    model=ddp.module;initial=cpu_copy(model.state_dict());opt=cpu_copy(optimizer.state_dict())
    rng=rng_state(device);epoch=dataset.epoch;results={}
    try:
        phase=phase_state(step,g)['phase_id']
        epochs=range((phase-1)*2,phase*2)
        chosen=max(epochs,key=lambda e:dataset.records.seal['epoch_max_sequence_tokens'][e])
        dataset.set_epoch(chosen)
        row=dataset.records.seal['epoch_longest_rows'][chosen]
        batch=collective('phase longest input',lambda:collate([dataset[row]]*g['microbatch'],tokenizer))
        for p in model.parameters():
            if p.grad is not None:p.grad=None
        for i in range(2):
            set_lrs(optimizer,step+i,g)
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            loss,audit,_=optimizer_update(ddp,[batch]*g['accumulation'],[True]*g['accumulation'],optimizer,device,collective=collective,detailed=True)
            peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,device=device,dtype=torch.int64)
            dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            results[f'update{i+1}']=dict(loss=loss,gradient_l2=audit['l2'],peak_bytes=int(peak))
        set_lrs(optimizer,step+2,g)
        states=[None]*dist.get_world_size()
        dist.all_gather_object(states,rng_state(device))
        def publish_probe():
            if dist.get_rank()!=0:return
            value=checkpoint.payload(model,optimizer,contract,step+2,states,frozen_digest(model))
            checkpoint.validate(value,model,optimizer,contract,allow_complete=True)
            with tempfile.TemporaryDirectory(prefix='.checkpoint-probe-',dir=checkpoint_root) as temporary:
                path=Path(temporary)/f'model--step-{step+2}.ckpt'
                checkpoint.save(path,value)
                reloaded=torch.load(path,map_location='cpu',weights_only=True)
                checkpoint.validate(reloaded,model,optimizer,contract,allow_complete=True)
                for name,p in model.state_dict().items():
                    if not torch.equal(p.detach().cpu(),reloaded['state_dict'][name]):raise ValueError('probe saved tensor differs: '+name)
        collective('probe checkpoint CPU snapshot/publish/reload',publish_probe)
    finally:
        model.load_state_dict(initial,strict=True);optimizer.load_state_dict(opt);optimizer.zero_grad(set_to_none=True)
        dataset.set_epoch(epoch);restore_rng(rng,device);gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    return dict(phase_id=phase,updates=results,checkpoint_publish_reload='PASS',formal_updates_consumed=0,model_optimizer_rng_restored=True)
