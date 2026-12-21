"""Native microbatch-mean CE and six named groups / four LR curves; read_final W,b,U separate."""
from contextlib import nullcontext
import torch
import torch.distributed as dist
from .contract import PEAKS,DECAYS,lr_at,ROUTER_INIT_BIAS
from .model import parameter_role,gradient_audit

def build_optimizer(model,g):
    grouped={role:[] for role in PEAKS};seen=set()
    for name,p in model.named_parameters():
        if p.requires_grad:
            if id(p) in seen:raise ValueError('duplicate optimizer Parameter')
            seen.add(id(p));grouped[parameter_role(name,p)].append(p)
    if not all(grouped.values()):raise ValueError('all six decay/LR groups must be nonempty')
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
    routing=torch.zeros((6,7),device=device,dtype=torch.float64)
    final_read=torch.zeros(3,device=device,dtype=torch.float64)
    try:
        for micro,(batch,real) in enumerate(zip(batches,active)):
            count=torch.tensor(int(real),device=device)
            dist.all_reduce(count)
            if not count.item():raise ValueError('entirely empty accumulation microbatch')
            with ddp.no_sync() if micro+1<len(batches) else nullcontext():
                loss=collective('native MeSH forward',lambda:ddp(move(batch,device),is_real=real))
                factor=dist.get_world_size()/count.item() if real else 0.
                total_loss+=loss.detach()*factor/len(batches)
                (loss*factor/len(batches)).backward()
            core=ddp.module.audio_lm.text_model.model.model
            routing+=core.last_router_stats
            if core.last_final_read_stats is None:
                raise ValueError('missing final-read output conditioning diagnostics')
            final_read+=core.last_final_read_stats
            core.last_router_stats=None
            core.last_final_read_stats=None
        audit=collective('FP32 synchronized gradients',lambda:gradient_audit(ddp.module,detailed=detailed))
        params=[p for p in ddp.module.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        audit['after_clip_l2']=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params]))))
        optimizer.step()
        dist.all_reduce(total_loss);dist.all_reduce(routing);dist.all_reduce(final_read)
        summary={}
        for name,row in zip(ROUTER_INIT_BIAS,routing.cpu().tolist()):
            n=row[-1]
            summary[name]={'valid_tokens':int(n),'mean_probabilities':[x/n if n else None for x in row[:5]],
                           'entropy':row[5]/n if n else None}
        base_sq,output_sq,count=final_read.cpu().tolist()
        base_rms=(base_sq/count)**.5 if count else None
        output_rms=(output_sq/count)**.5 if count else None
        summary['read_final']['output_conditioning']={
            'base_logits_rms':base_rms,'output_logits_rms':output_rms,
            'output_over_base_rms':output_rms/base_rms if base_rms else None,
            'U_l2_after_update':float(core.final_read_output.weight.detach().norm()),
            'valid_tokens':int(count/5)}
        return float(total_loss/dist.get_world_size()),audit,summary
    finally:
        ddp.module.audio_lm.text_model.model.model.last_router_stats=None
        ddp.module.audio_lm.text_model.model.model.last_final_read_stats=None
