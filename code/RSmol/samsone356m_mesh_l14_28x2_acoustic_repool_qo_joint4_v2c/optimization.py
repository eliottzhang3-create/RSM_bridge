"""Native microbatch-mean CE and eleven named groups / two independent two-epoch LR cycles."""
from contextlib import nullcontext
import torch
import torch.distributed as dist
from .contract import PEAKS,DECAYS,lr_at,ROUTER_INIT_BIAS,phase_state
from .model import parameter_role,gradient_audit,trainable_name

def build_optimizer(model,g,completed=0):
    grouped={role:[] for role in PEAKS};seen=set()
    for name,p in model.named_parameters():
        if trainable_name(name):
            if id(p) in seen:raise ValueError('duplicate optimizer Parameter')
            seen.add(id(p));grouped[parameter_role(name,p)].append(p)
    if not all(grouped.values()):raise ValueError('all eleven named groups must be nonempty')
    return torch.optim.AdamW([dict(params=ps,role=role,lr=lr_at(completed,g,role),phase_id=phase_state(completed,g)['phase_id'],weight_decay=DECAYS[role])
        for role,ps in grouped.items()],betas=(.9,.999),eps=1e-8,foreach=False,fused=False)

def set_lrs(optimizer,completed,g):
    for group in optimizer.param_groups:
        if group['phase_id']!=phase_state(completed,g)['phase_id']:raise ValueError('phase boundary requires a fresh optimizer')
        group['lr']=lr_at(completed,g,group['role'])

def start_phase2(model,optimizer,g,completed):
    """Change only the optimizer; never reinstall/copy/reseed model modules."""
    if completed!=g['phase_steps'] or any(group['phase_id']!=1 for group in optimizer.param_groups):
        raise ValueError('phase2 reset must happen exactly once at E2-E3')
    optimizer.zero_grad(set_to_none=True)
    return build_optimizer(model,g,completed)


def move(batch,device):
    return {k:{n:t.to(device) for n,t in v.items()} if isinstance(v,dict) else v.to(device) for k,v in batch.items()}

def optimizer_update(ddp,batches,active,optimizer,device,*,collective,detailed=False):
    if not batches or len(batches)!=len(active):raise ValueError('aligned nonempty accumulation required')
    optimizer.zero_grad(set_to_none=True)
    total_loss=torch.zeros((),device=device)
    routing=torch.zeros((6,7),device=device,dtype=torch.float64)
    repooling=torch.zeros(39,device=device,dtype=torch.float64)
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
            repooling+=core.last_repool_stats*int(real)
            core.last_router_stats=None
            core.last_repool_stats=None
        audit=collective('FP32 synchronized gradients',lambda:gradient_audit(ddp.module,detailed=detailed))
        params=[p for p in ddp.module.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        audit['after_clip_l2']=float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params]))))
        optimizer.step()
        dist.all_reduce(total_loss);dist.all_reduce(routing)
        dist.all_reduce(repooling)
        row=repooling.cpu().tolist();n=row[0]
        audit['repool']=dict(valid_audio_tokens=int(n),mean_entry_rms=row[1]/n if n else None,
            mean_difference_rms=row[2]/n if n else None,mean_injected_rms=row[3]/n if n else None,
            mean_relative_rms=row[4]/n if n else None,relative_rms_histogram=dict(zip(
                ('lt1e-4','1e-4_to1e-3','1e-3_to1e-2','1e-2_to0.1','ge0.1'),[int(x) for x in row[5:10]])),
            sigmoid_gamma_used=row[10]/n if n else None,
            gamma_logit_next=float(ddp.module.audio_lm.text_model.model.model.repool.gamma_logit.detach()))
        window_mean=row[11]/n if n else None
        score_mean=row[23]/row[22] if row[22] else None
        module=ddp.module.audio_lm.text_model.model.model.repool
        audit['repool']['v2a']=dict(mean_window_gate=window_mean,
            std_window_gate=max(0.,row[12]/n-window_mean**2)**.5 if n else None,
            window_gate_histogram=dict(zip(('lt0.5','0.5_to1','1_to1.5','ge1.5'),[int(x) for x in row[13:17]])),
            mean_fusion_entropy=row[17]/n if n else None,mean_fusion_kl_to_prior=row[18]/n if n else None,
            mean_question_beta=row[19]/n if n else None,mean_options_beta=row[20]/n if n else None,
            mean_max_region_beta=row[21]/n if n else None,score_cells=int(row[22]),mean_match_score=score_mean,
            std_match_score=max(0.,row[24]/row[22]-score_mean**2)**.5 if row[22] else None,
            fusion_scale_next=module.fusion_scale.detach().cpu().tolist(),
            window_gate_scale_next=module.window_gate_scale.detach().cpu().tolist(),
            window_gate_bias_next=module.window_gate_bias.detach().cpu().tolist())
        centered_mean=row[29]/n if n else None
        audit['repool']['v2c']=dict(mean_detail_injected_rms=row[25]/n if n else None,
            mean_relevance_injected_rms=row[26]/n if n else None,
            mean_detail_relative_rms=row[27]/n if n else None,mean_relevance_relative_rms=row[28]/n if n else None,
            mean_centered_gate=centered_mean,std_centered_gate=max(0.,row[30]/n-centered_mean**2)**.5 if n else None,
            mean_abs_centered_gate=row[31]/n if n else None,
            mean_path_cosine=row[32]/row[33] if row[33] else None,path_cosine_windows=int(row[33]),
            mean_combined_over_path_rms_sum=row[34]/row[35] if row[35] else None,nonzero_path_windows=int(row[35]),
            sigmoid_relevance_gamma_used=row[36]/n if n else None,mean_relevance_vector_rms_used=row[37]/n if n else None,
            nonzero_relevance_windows=int(row[38]),relevance_gamma_logit_next=float(module.relevance_gamma_logit.detach()),
            relevance_vector_rms_next=float(module.relevance_vector.detach().square().mean().sqrt()),
            relevance_gamma_logit_gradient=float(module.relevance_gamma_logit.grad),
            relevance_vector_gradient_l2=audit['repool_gradient_l2']['relevance_vector'])
        summary={}
        for name,row in zip(ROUTER_INIT_BIAS,routing.cpu().tolist()):
            n=row[-1]
            summary[name]={'valid_tokens':int(n),'mean_probabilities':[x/n if n else None for x in row[:5]],
                           'entropy':row[5]/n if n else None}
        return float(total_loss/dist.get_world_size()),audit,summary
    finally:
        ddp.module.audio_lm.text_model.model.model.last_router_stats=None
