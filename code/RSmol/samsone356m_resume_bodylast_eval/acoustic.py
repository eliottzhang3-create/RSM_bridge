"""Explicit per-question acoustic context, no persistent forward or KV state."""
import torch
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm.acoustic import pool_acoustic,pack_segments


def audit(module,width):
    from samsone356m_mesh_l14_28x2_acoustic_bodylast_qnorm.acoustic import AcousticRetrieval,QueryRMSNorm
    shapes={'query_norm.weight':(width,),'q.weight':(128,width),'k.weight':(128,384),
        'v.weight':(128,384),'o.weight':(width,128)}
    if (type(module) is not AcousticRetrieval or type(module.query_norm) is not QueryRMSNorm
            or module.query_norm.eps!=1e-5 or set(dict(module.named_children()))!={'query_norm','q','k','v','o'}
            or {n:tuple(p.shape) for n,p in module.named_parameters()}!=shapes
            or any(type(getattr(module,n)) is not torch.nn.Linear or getattr(module,n).bias is not None for n in ('q','k','v','o'))):
        raise ValueError('exact learned query RMSNorm and four bias-free acoustic projections required')
    return sum(p.numel() for p in module.parameters())


def context(raw,valid_samples):
    high,mask=pool_acoustic(raw,torch.tensor(valid_samples,dtype=torch.long,device=raw.device))
    packed,valid=pack_segments(high,mask,torch.zeros(len(valid_samples),dtype=torch.long,device=raw.device),1)
    if not bool(torch.isfinite(packed).all()):raise ValueError('nonfinite acoustic context')
    description=dict(version='native_single_whisper_masked150_v1',valid_samples=list(valid_samples),
        valid_bins_per_segment=mask.sum(-1).cpu().tolist(),features=tensor_fingerprint(packed),mask=tensor_fingerprint(valid))
    return dict(acoustic_features=packed,acoustic_mask=valid),description


def options(description,prefix_length,device):
    mask=torch.zeros((1,prefix_length),dtype=torch.bool,device=device)
    ids=description['option_ids'];offset=prefix_length-len(ids)
    if offset<52:raise ValueError('native audio prefix missing before options')
    positions=[offset+i for i in description['body_end_positions'] if i>=0]
    mask[0,positions]=True
    return mask


def extend(context,length):
    if context is None:return {}
    original=context['option_mask'];extra=length-original.shape[1]
    if extra<0:raise ValueError('cannot drop original acoustic query prefix')
    mask=torch.cat((original,torch.zeros((1,extra),dtype=torch.bool,device=original.device)),1)
    return dict(acoustic_features=context['acoustic_features'],acoustic_mask=context['acoustic_mask'],option_mask=mask)


def reference_delta(module,core1,features,audio_mask,option_mask):
    """Independent dense four-head equations, not AcousticRetrieval.forward."""
    norm=core1*torch.rsqrt((core1*core1).mean(-1,keepdim=True)+1e-5)*module.query_norm.weight
    q=torch.nn.functional.linear(norm,module.q.weight).reshape(1,-1,4,32).transpose(1,2)
    k=torch.nn.functional.linear(features,module.k.weight).reshape(1,-1,4,32).transpose(1,2)
    v=torch.nn.functional.linear(features,module.v.weight).reshape(1,-1,4,32).transpose(1,2)
    scores=torch.matmul(q,k.transpose(-1,-2))/(32**.5)
    scores=scores.masked_fill(~audio_mask[:,None,None,:],float('-inf'))
    result=torch.matmul(scores.softmax(-1),v).transpose(1,2).reshape(1,-1,128)
    return torch.nn.functional.linear(result,module.o.weight)*option_mask[:,:,None]
