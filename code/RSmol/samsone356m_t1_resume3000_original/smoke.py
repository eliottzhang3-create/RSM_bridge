"""Probe original-order longest text using restored Adam, then restore all state."""
import gc
import torch
import torch.distributed as dist
from .checkpoint import rng_state,restore_rng
from .data import collate
from .optimization import optimizer_update,set_lrs


def cpu_copy(value):
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_copy(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_copy(v) for v in value)
    return value


def node_smoke(ddp,dataset,tokenizer,g,device,collective,optimizer,step):
    model=ddp.module;initial=cpu_copy(model.state_dict());moments=cpu_copy(optimizer.state_dict())
    rng=rng_state(device);epoch=dataset.epoch;results={}
    try:
        dataset.set_epoch(1)
        batch=collective('original-order longest continuation row',lambda:
            collate([dataset[dataset.records.seal['longest_row']]]*g['microbatch'],tokenizer))
        for phase,completed in (('restored_moments',step),('second_update',step+1)):
            set_lrs(optimizer,completed,g)
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            loss,audit=optimizer_update(ddp,[batch]*g['accumulation'],[True]*g['accumulation'],
                optimizer,device,collective=collective,detailed=True)
            peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,device=device,dtype=torch.int64)
            dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            results[phase]=dict(loss=loss,gradient_l2=audit['l2'],peak_allocated_bytes_all_rank_max=int(peak))
    finally:
        model.load_state_dict(initial,strict=True);optimizer.load_state_dict(moments)
        optimizer.zero_grad(set_to_none=True);dataset.set_epoch(epoch)
        restore_rng(rng,device);del initial,moments;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()
    return dict(phases=results,formal_updates_consumed=0,model_optimizer_rng_epoch_restored=True,
        source_completed_updates=step,option_order='original',probe='exact production micro4/GA4 and restored Adam moments')
