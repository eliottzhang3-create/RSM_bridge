"""Global token CE, microbatch auxiliary objectives and exact gradient diagnostics."""
from __future__ import annotations

from contextlib import nullcontext
import math
import torch
import torch.distributed as dist

from .contract import DECAYS, PEAKS, LB_COEFFICIENT, Z_COEFFICIENT, lr_at
from .model import active_parameter, gradient_audit, parameter_role


def build_optimizer(model, g):
    grouped = {role: [] for role in PEAKS}
    for name, p in model.named_parameters():
        if p.requires_grad:
            grouped[parameter_role(name, p)].append(p)
    if not all(grouped.values()):
        raise ValueError("all seven named optimizer roles must be nonempty")
    return torch.optim.AdamW([
        {"params": params, "role": role, "lr": lr_at(0, g, role), "weight_decay": DECAYS[role]}
        for role, params in grouped.items()], betas=(.9, .999), eps=1e-8, foreach=False, fused=False)


def set_lrs(optimizer, completed, g):
    for group in optimizer.param_groups:
        group["lr"] = lr_at(completed, g, group["role"])


def move(batch, device):
    return {key: {k: v.to(device) for k, v in value.items()} if isinstance(value, dict) else value.to(device)
            for key, value in batch.items()}


def ce_only_gradient_ratios(model):
    values = {"all_active":0., "router":0.}
    for name,p in model.named_parameters():
        if p.requires_grad:
            squared = float(p.grad.detach().double().square().sum())
            values["all_active"] += squared
            if parameter_role(name,p) == "router": values["router"] += squared
    return {name:{"aux_grad_norm":0., "ce_grad_norm":math.sqrt(value), "aux_over_ce":0.,
                  "near_zero_ce":value < 1e-24, "mode":"CE_ONLY_AUX_DISABLED"} for name,value in values.items()}


def optimizer_update(ddp, batches, active, optimizer, device, g, completed, collective, *, diagnose=False, detailed=False,
                     sources_by_micro=None):
    world = dist.get_world_size()
    if len(batches) != len(active) or not batches:
        raise ValueError("nonempty aligned accumulation window required")
    denominators = torch.tensor([
        sum(int(b["response_mask_batch"].sum()) for b, real in zip(batches, active) if real),
        sum(active)], device=device, dtype=torch.int64)
    dist.all_reduce(denominators)
    total_tokens, micros = map(int, denominators.tolist())
    if not total_tokens or not micros:
        raise ValueError("globally empty optimizer update")
    ce_factor, aux_factor = world/total_tokens, world/micros
    phase_b = True
    for group in optimizer.param_groups:
        if group["lr"] != lr_at(completed, g, group["role"]):
            raise ValueError("actual optimizer LR differs from named schedule")
    optimizer.zero_grad(set_to_none=True)
    losses = torch.zeros(3, device=device, dtype=torch.float64)
    counts = torch.zeros(2, 20, 4, device=device, dtype=torch.int64)
    tokens = torch.zeros(2, 20, device=device, dtype=torch.int64)
    entropy = torch.zeros(2, 20, device=device, dtype=torch.float64)
    spans = torch.zeros_like(entropy)
    logit_min = torch.full_like(entropy, float('inf'))
    logit_max = torch.full_like(entropy, float('-inf'))
    source_losses = {}
    by_pass = torch.zeros(2,2,device=device,dtype=torch.float64)
    branch = torch.zeros(2,20,2,device=device,dtype=torch.float64)
    gates = torch.zeros(20,2,9,device=device,dtype=torch.float64)
    gate_min = torch.full((20,2),float('inf'),device=device,dtype=torch.float64)
    gate_max = torch.full((20,2),float('-inf'),device=device,dtype=torch.float64)
    overlap = torch.zeros(20,3,device=device,dtype=torch.int64)
    ddp.module.diagnostics = diagnose
    for micro, (batch, real) in enumerate(zip(batches, active)):
        with ddp.no_sync() if micro+1 < len(batches) else nullcontext():
            parts = collective("native SPRI forward", lambda: ddp(move(batch, device), is_real=real))
            # Aux metrics are detached and absent from this computation graph.
            loss = parts["ce_sum"]*ce_factor
            collective("finite SPRI loss", lambda: _finite_loss(loss))
            loss.backward()
        losses += torch.stack([parts["ce_sum"].detach(), parts["lb"].detach()*int(real), parts["z"].detach()*int(real)]).double()
        counts += parts["counts"]
        tokens += parts["tokens"]
        entropy += parts["entropy_sum"].double()
        spans += parts["logit_span_sum"]
        logit_min = torch.minimum(logit_min, parts["logit_min"])
        logit_max = torch.maximum(logit_max, parts["logit_max"])
        by_pass += torch.stack((parts['lb_by_pass'],parts['z_by_pass'])).detach().double()*int(real)
        if diagnose:
            if real and sources_by_micro is not None:
                names = sources_by_micro[micro]
                if len(names) != len(parts["sample_ce_sum"]):
                    raise ValueError("source labels and actual microbatch size differ")
                for source, value, count in zip(names, parts["sample_ce_sum"].tolist(), parts["sample_answer_tokens"].tolist()):
                    entry = source_losses.setdefault(source, [0., 0])
                    entry[0] += value; entry[1] += count
            branch += parts['branch_squares']
            raw = parts['gates']
            gates += raw
            gate_min = torch.minimum(gate_min, torch.where(raw[:,:,8]>0,raw[:,:,2],float('inf')))
            gate_max = torch.maximum(gate_max, torch.where(raw[:,:,8]>0,raw[:,:,3],float('-inf')))
            overlap += parts['routing_overlap']
    ddp.module.diagnostics = False
    audit = collective("FP32 synchronized gradients", lambda: gradient_audit(ddp.module, detailed=detailed, phase_b=phase_b))
    ratio = collective("gradient decomposition", lambda: ce_only_gradient_ratios(ddp.module)
                       if diagnose and dist.get_rank() == 0 else None)
    parameters = [p for n, p in ddp.module.named_parameters() if active_parameter(n, p, phase_b)]
    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    after = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in parameters]))))
    optimizer.step()
    for tensor in (losses, counts, tokens, entropy, by_pass, spans):
        dist.all_reduce(tensor)
    dist.all_reduce(logit_min, op=dist.ReduceOp.MIN)
    dist.all_reduce(logit_max, op=dist.ReduceOp.MAX)
    ce = float(losses[0]/total_tokens)
    lb, z = float(losses[1]/micros), float(losses[2]/micros)
    audit.update(after_clip_l2=after, phase="LOOP_SFT", gradient_ratio=ratio)
    metrics = {"loss": ce+LB_COEFFICIENT*lb+Z_COEFFICIENT*z, "ce": ce, "lb_mean40": lb,
               "lb_coefficient": LB_COEFFICIENT, "z_coefficient": Z_COEFFICIENT,
               "z_mean40": z, "weighted_lb": LB_COEFFICIENT*lb, "weighted_z": Z_COEFFICIENT*z,
               "global_answer_tokens": total_tokens, "nonempty_rank_microbatches": micros,
               "routing_counts": counts.cpu().tolist(), "routing_valid_tokens": tokens.cpu().tolist(),
               "routing_assignment_share": (counts.double()/(2*tokens.clamp_min(1)[:, :, None])).cpu().tolist(),
               "router_entropy": (entropy/tokens.clamp_min(1)).cpu().tolist()}
    metrics.update(router_logit_span_mean=(spans/tokens.clamp_min(1)).cpu().tolist(),
                   router_logit_min=logit_min.cpu().tolist(), router_logit_max=logit_max.cpu().tolist(),
                   loss_mode="CE_ONLY_ANSWER_PLUS_EOS", aux_metrics_detached=True)
    metrics.update(lb_mean20_by_pass=(by_pass[0]/micros).cpu().tolist(),
                   z_mean20_by_pass=(by_pass[1]/micros).cpu().tolist(), routing_axes=['pass','physical_L6_to_L25','expert'])
    if diagnose:
        gathered = [None]*world
        dist.all_gather_object(gathered, source_losses)
        merged = {}
        for mapping in gathered:
            for name,(value,count) in mapping.items():
                entry = merged.setdefault(name,[0.,0]); entry[0] += value; entry[1] += count
        metrics['source_ce_current_update'] = {name:{'ce':value/count, 'answer_tokens':count}
            for name,(value,count) in merged.items() if count}
        for tensor in (branch,gates,overlap):
            dist.all_reduce(tensor)
        dist.all_reduce(gate_min,op=dist.ReduceOp.MIN); dist.all_reduce(gate_max,op=dist.ReduceOp.MAX)
        n = gates[:,:,8].clamp_min(1)
        metrics['loop_diagnostics'] = {
            'token_scope':'all effective audio/SEP/prompt/answer tokens; sums over all ranks and micros',
            'routed_over_shared_fro_by_pass': _ratios(branch[:,: ,0],branch[:,:,1]),
            'gates': {'axes':['physical_L6_to_L25','attention_or_moe'],
                'mean':(gates[:,:,0]/n).cpu().tolist(),
                'std':(gates[:,:,1]/n-(gates[:,:,0]/n).square()).clamp_min(0).sqrt().cpu().tolist(),
                'min':gate_min.cpu().tolist(),'max':gate_max.cpu().tolist(),
                'below_0p01_fraction':(gates[:,:,4]/n).cpu().tolist(),
                'above_0p99_fraction':(gates[:,:,5]/n).cpu().tolist(),
                'gated_update_over_residual_fro':_ratios(gates[:,:,6],gates[:,:,7])},
            'top2_set_overlap_counts_both_one_none':overlap.cpu().tolist(),
            'top2_any_new_expert_fraction':((overlap[:,1]+overlap[:,2]).double()/overlap.sum(-1).clamp_min(1)).cpu().tolist()}
    return metrics, audit


def _finite_loss(loss):
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite SPRI loss; optimizer not advanced")


def _ratios(numerator,denominator):
    a,b=numerator.detach().cpu(),denominator.detach().cpu()
    return [[math.sqrt(float(x/y)) if float(y)>1e-24 else None for x,y in zip(row_a,row_b)] for row_a,row_b in zip(a,b)]
