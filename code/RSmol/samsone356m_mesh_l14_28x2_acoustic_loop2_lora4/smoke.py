"""Probe current trainability phase with allocated Adam; restore all state."""
import gc
import torch
import torch.distributed as dist
from .checkpoint import rng_state,restore_rng
from .data import collate
from .optimization import set_lrs,optimizer_update

def cpu_copy(v):
    if torch.is_tensor(v):return v.detach().cpu().clone()
    if isinstance(v,dict):return {k:cpu_copy(x) for k,x in v.items()}
    if isinstance(v,list):return [cpu_copy(x) for x in v]
    if isinstance(v,tuple):return tuple(cpu_copy(x) for x in v)
    return v

def node_smoke(ddp,dataset,tokenizer,g,device,collective,optimizer,step):
    model=ddp.module;initial=cpu_copy(model.state_dict());opt=cpu_copy(optimizer.state_dict())
    rng=rng_state(device);epoch=dataset.epoch;phase=model.training_phase;results={}
    try:
        dataset.set_epoch(dataset.records.seal['longest_epoch'])
        batch=collective('four-view longest input',lambda:collate([dataset[dataset.records.seal['longest_row']]]*g['microbatch'],tokenizer))
        for p in model.parameters():
            if p.grad is not None:p.grad=None
        for which in (1,2):
            if which!=phase:continue
            for i in range(2):
                set_lrs(optimizer,step+i,g)
                if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
                loss,audit,_=optimizer_update(ddp,[batch]*g['accumulation'],[True]*g['accumulation'],optimizer,device,collective=collective,detailed=True)
                peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,device=device,dtype=torch.int64)
                dist.all_reduce(peak,op=dist.ReduceOp.MAX)
                results[f'phase{which}_update{i}']=dict(loss=loss,gradient_l2=audit['l2'],peak_bytes=int(peak))
    finally:
        model.load_state_dict(initial,strict=True);optimizer.load_state_dict(opt);optimizer.zero_grad(set_to_none=True)
        dataset.set_epoch(epoch);restore_rng(rng,device);gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    return dict(phases=results,formal_updates_consumed=0,model_optimizer_rng_restored=True,probe_phase=phase)
