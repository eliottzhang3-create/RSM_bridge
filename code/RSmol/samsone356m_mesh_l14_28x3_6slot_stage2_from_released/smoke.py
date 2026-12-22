"""Actual micro4/GA4 longest sequence, including allocated Adam moments; restore all."""
import gc
import torch
import torch.distributed as dist
from .checkpoint import rng_state,restore_rng
from .data import collate
from .optimization import build_optimizer,optimizer_update,set_lrs

def node_smoke(ddp,dataset,tokenizer,g,device,collective):
    model=ddp.module
    initial={n:x.detach().cpu().clone() for n,x in model.state_dict().items()}
    rng=rng_state(device);optimizer=build_optimizer(model,g);results={}
    original_epoch=dataset.epoch
    try:
        dataset.set_epoch(dataset.records.seal["longest_epoch"])
        def load():
            return collate([dataset[dataset.records.seal['longest_row']]]*g['microbatch'],tokenizer)
        batch=collective('GPU longest-row smoke input',load)
        for phase,completed in (('first',0),('allocated_moments',1)):
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            set_lrs(optimizer,completed,g)
            loss,grads,routing=optimizer_update(ddp,[batch]*g['accumulation'],[True]*g['accumulation'],
                optimizer,device,collective=collective,detailed=True)
            peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0,
                device=device,dtype=torch.int64)
            dist.all_reduce(peak,op=dist.ReduceOp.MAX)
            results[phase]=dict(loss=loss,gradient_l2=grads['l2'],after_clip_l2=grads['after_clip_l2'],
                peak_allocated_bytes_all_rank_max=int(peak),routing=routing)
    finally:
        dataset.set_epoch(original_epoch)
        model.load_state_dict(initial,strict=True)
        optimizer.zero_grad(set_to_none=True)
        del optimizer,initial
        model.audio_lm.text_model.model.model.last_router_stats=None
        gc.collect();restore_rng(rng,device)
        if device.type=='cuda':torch.cuda.empty_cache()
    return dict(phases=results,formal_updates_consumed=0,state_rng_restored=True,
        probe='longest across both epoch views; exact production micro4/GA4; no truncation or geometry fallback')
