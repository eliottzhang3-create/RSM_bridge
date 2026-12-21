"""Native microbatch-mean CE and five named groups / three independent LR curves."""
from contextlib import nullcontext
import torch
import torch.distributed as dist
from .contract import PEAKS,DECAYS,lr_at,ROUTER_INIT_BIAS
from .contract import LOSS_METRIC_NAMES
from .model import parameter_role,gradient_audit

def build_optimizer(model,g):
    grouped={role:[] for role in PEAKS};seen=set()
    for name,p in model.named_parameters():
        if p.requires_grad:
            if id(p) in seen:raise ValueError('duplicate optimizer Parameter')
            seen.add(id(p));grouped[parameter_role(name,p)].append(p)
    if not all(grouped.values()):raise ValueError('all five decay/LR groups must be nonempty')
    return torch.optim.AdamW([dict(params=ps,role=role,lr=lr_at(0,g,role),weight_decay=DECAYS[role])
        for role,ps in grouped.items()],betas=(.9,.999),eps=1e-8,foreach=False,fused=False)

def set_lrs(optimizer,completed,g):
    for group in optimizer.param_groups:group['lr']=lr_at(completed,g,group['role'])

def move(batch,device):
    return {k:{n:t.to(device) for n,t in v.items()} if isinstance(v,dict) else v.to(device) for k,v in batch.items()}

def optimizer_update(ddp,batches,active,optimizer,device,*,collective,detailed=False):
    if not batches or len(batches)!=len(active):raise ValueError('aligned nonempty accumulation required')
    optimizer.zero_grad(set_to_none=True)
    total_loss=torch.zeros((),device=device)
    diagnostics=torch.zeros(len(LOSS_METRIC_NAMES),device=device,dtype=torch.float64)
    loss_counts=torch.zeros(2,device=device,dtype=torch.long)
    routing=torch.zeros((6,7),device=device,dtype=torch.float64)
    try:
        for micro,(batch,real) in enumerate(zip(batches,active)):
            count=torch.tensor(int(real),device=device)
            dist.all_reduce(count)
            if not count.item():raise ValueError('entirely empty accumulation microbatch')
            with ddp.no_sync() if micro+1<len(batches) else nullcontext():
                loss=collective('native MeSH forward',lambda:ddp(move(batch,device),is_real=real))
                factor=dist.get_world_size()/count.item() if real else 0.
                diagnostics+=ddp.module.last_loss_metrics*factor/len(batches)
                loss_counts+=ddp.module.last_loss_counts*int(real)
                ddp.module.last_loss_metrics=None;ddp.module.last_loss_counts=None
                total_loss+=loss.detach()*factor/len(batches)
                (loss*factor/len(batches)).backward()
            core=ddp.module.audio_lm.text_model.model.model
            routing+=core.last_router_stats
            core.last_router_stats=None
        audit=collective('FP32 synchronized gradients',lambda:gradient_audit(ddp.module,detailed=detailed))
        params=[p for p in ddp.module.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        audit['after_clip_l2']=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params]))))
        optimizer.step()
        dist.all_reduce(total_loss);dist.all_reduce(routing)
        summary={}
        for name,row in zip(ROUTER_INIT_BIAS,routing.cpu().tolist()):
            n=row[-1]
            summary[name]={'valid_tokens':int(n),'mean_probabilities':[x/n if n else None for x in row[:5]],
                           'entropy':row[5]/n if n else None}
        dist.all_reduce(diagnostics);dist.all_reduce(loss_counts)
        audit['loss_metrics']=dict(zip(LOSS_METRIC_NAMES,(diagnostics/dist.get_world_size()).cpu().tolist()))
        audit['loss_counts']=dict(zip(('samples','target_tokens'),loss_counts.cpu().tolist()))
        return float(total_loss/dist.get_world_size()),audit,summary
    finally:
        ddp.module.audio_lm.text_model.model.model.last_router_stats=None
