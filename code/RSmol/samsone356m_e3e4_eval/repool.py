"""Explicit502 inference context and independent dense local30 reference."""
import torch
import torch.nn.functional as F
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_mesh_l14_28x2_acoustic_repool_qo.repool import AcousticRepool,QueryRMSNorm,frame_mask


def audit(module,width,projector=None):
    shape_reference=module.projector2 if projector is None else projector
    shapes={'gamma_logit':(),'query_norm.weight':(width,),'q.weight':(128,width),'k.weight':(128,384)}
    shapes.update({'projector2.'+n:tuple(p.shape) for n,p in shape_reference.named_parameters()})
    if (type(module) is not AcousticRepool or type(module.query_norm) is not QueryRMSNorm or module.query_norm.eps!=1e-5
            or module.force_uniform is not False or type(module.projector2) is not type(shape_reference)
            or set(dict(module.named_children()))!={'query_norm','q','k','projector2'}
            or {n:tuple(p.shape) for n,p in module.named_parameters()}!=shapes
            or any(type(getattr(module,n)) is not torch.nn.Linear or getattr(module,n).bias is not None for n in ('q','k'))):
        raise ValueError('exact502 learned Q/K/Norm/gamma/P2 inventory required')
    p1=[] if projector is None else list(projector.parameters());p2=list(module.projector2.parameters())
    if any(a is b or a.device.type!='meta' and b.device.type!='meta' and a.data_ptr()==b.data_ptr() for a in p1 for b in p2):
        raise ValueError('P1/P2 must have independent Parameter objects and storage')
    # Learned final P2 and gate are authoritative; no equality or reset to init.
    return sum(p.numel() for p in module.parameters())


def context(raw,valid_samples,average):
    n=len(valid_samples)
    valid=frame_mask(torch.tensor(valid_samples,dtype=torch.long,device=raw.device),raw.device)
    if (raw.shape!=(n,1500,384) or average.shape!=(n,50,384) or raw.dtype!=torch.float32
            or average.dtype!=torch.float32 or not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(average).all())):
        raise ValueError('finite native raw1500/average50 required')
    assignment=torch.zeros(n,dtype=torch.long,device=raw.device)
    positions=1+51*torch.arange(n,device=raw.device)[:,None]+torch.arange(50,device=raw.device)[None]
    result=dict(audio_raw=raw,audio_valid_frames=valid,audio_average=average,audio_assignment=assignment,audio_positions=positions)
    description=dict(version='native_single_whisper_local30_repool_v1',valid_samples=list(valid_samples),
        valid_frames_per_segment=valid.sum(-1).cpu().tolist(),**{k:tensor_fingerprint(v) for k,v in result.items()})
    return result,description


def regions(description,length,device):
    ids=description['option_ids'];offset=length-len(ids)
    if offset<52:raise ValueError('missing audio prefix')
    result=torch.full((1,length),-2,dtype=torch.long,device=device)
    result[:,offset:]=torch.tensor(ids,dtype=torch.long,device=device)
    return result


def extend(context,length):
    original=context['query_regions'];extra=length-original.shape[1]
    if extra<0:raise ValueError('cannot drop full original prompt')
    return dict(context,query_regions=torch.cat([original,torch.full((1,extra),-2,dtype=torch.long,device=original.device)],1))


def projector_reference(module,x):
    y=F.linear(x,module.linear1.weight,module.linear1.bias)
    y=y+F.linear(F.gelu(y),module.linear2.weight,module.linear2.bias)
    return F.layer_norm(y,module.layer_norm.normalized_shape,module.layer_norm.weight,module.layer_norm.bias,module.layer_norm.eps)


def reference_delta(module,core1,entry,context):
    """Dense independent perhead/region equations; never call repool.forward/weights."""
    raw=context['audio_raw'];n=raw.shape[0];valid=context['audio_valid_frames'].reshape(n,50,30)
    average=context['audio_average'];grouped=raw.reshape(n,50,30,384)
    keys=F.linear(raw,module.k.weight).reshape(n,50,30,4,32)
    delta=torch.zeros_like(entry)
    for s in range(n):
        b=int(context['audio_assignment'][s]);regions=context['query_regions'][b]
        distributions={}
        for region in sorted(set(regions[regions>=-1].tolist())):
            h=core1[b,regions==region]
            normalized=h*torch.rsqrt(h.square().mean(-1,keepdim=True)+1e-5)*module.query_norm.weight
            queries=F.linear(normalized,module.q.weight).reshape(-1,4,32)
            scores=torch.einsum('qhd,jthd->q h j t',queries,keys[s])/(32**.5)
            scores=scores.masked_fill(~valid[s][None,None],-torch.inf)
            scores=torch.where(valid[s].any(-1)[None,None,:,None],scores,torch.zeros_like(scores))
            probabilities=scores.softmax(-1)*valid[s][None,None]
            distributions[region]=probabilities.mean((0,1))
        question=distributions.get(-1);options=[v for k,v in distributions.items() if k>=0]
        choice=torch.stack(options).mean(0) if options else None
        if question is not None and choice is not None:weights=.5*question+.5*choice
        else:weights=question if question is not None else choice
        counts=valid[s].sum(-1)
        if weights is None:conditioned=average[s]
        else:
            if module.force_uniform:weights=valid[s]/counts.clamp_min(1)[:,None]
            valid_mean=(grouped[s]*valid[s][:,:,None]).sum(1)/counts.clamp_min(1)[:,None]
            attended=(grouped[s]*weights[:,:,None]).sum(1)
            conditioned=average[s]+(counts/30)[:,None]*(attended-valid_mean)
        difference=projector_reference(module.projector2,conditioned)-projector_reference(module.projector2,average[s])
        delta[b,context['audio_positions'][s]]=module.gamma_logit.sigmoid()*difference
    return delta
