"""Explicit per-question context and independent V2-B/V2-C dense equations."""
import importlib
import torch
import torch.nn.functional as F
from samsone_stage1.runtime import tensor_fingerprint
from . import registry


def audit(module,width,model,projector=None):
    spec=registry.MODELS[model];implementation=importlib.import_module(spec['package']+'.repool')
    from samsone.models.projectors import NonLinearProjector
    shapes={'gamma_logit':(),'fusion_scale':(4,),'window_gate_scale':(4,),'window_gate_bias':(4,),
        'query_norm.weight':(width,),'q.weight':(128,width),'k.weight':(128,384)}
    shapes.update({'projector2.'+n:shape for n,shape in {'linear1.weight':(width,384),'linear2.weight':(width,width),
        'layer_norm.weight':(width,),'layer_norm.bias':(width,)}.items()})
    children={'query_norm','q','k','projector2'};linear=('q','k')
    switches=['force_uniform','force_prior','force_unit_window_gate']
    if spec['variant']=='v2b':
        shapes.update({'v.weight':(384,384),'o.weight':(384,384)});children.update(('v','o'));linear+=('v','o')
    else:
        shapes.update(relevance_vector=(width,),relevance_gamma_logit=());switches+=['force_no_detail','force_no_relevance']
    if (type(module) is not implementation.AcousticRepool or type(module.query_norm) is not implementation.QueryRMSNorm
            or module.query_norm.eps!=1e-5 or type(module.projector2) is not NonLinearProjector
            or set(dict(module.named_children()))!=children or {n:tuple(p.shape) for n,p in module.named_parameters()}!=shapes
            or any(getattr(module,k,None) is not False for k in switches)
            or any(type(getattr(module,k)) is not torch.nn.Linear or getattr(module,k).bias is not None for k in linear)):
        raise ValueError('exact registered dynamic-fusion/Gate/P2 and variant-specific learned inventory required')
    if projector is not None:
        if type(projector) is not NonLinearProjector:raise ValueError('native P1 projector class differs')
        for a in projector.parameters():
            for b in module.projector2.parameters():
                if a is b or a.device.type!='meta' and b.device.type!='meta' and a.data_ptr()==b.data_ptr():
                    raise ValueError('P1/P2 must have independent Parameter objects and storage')
    count=sum(p.numel() for p in module.parameters())
    if width==960 and count!=spec['repool']['parameters']:raise ValueError('production branch parameter count differs')
    return count


def context(raw,valid_samples,average):
    n=len(valid_samples)
    samples=torch.tensor(valid_samples,dtype=torch.long,device=raw.device)
    if samples.shape!=(n,) or not bool(((samples>0)&(samples<=480000)).all()):raise ValueError('actual nonempty crop lengths required')
    valid=torch.arange(1500,device=raw.device)[None]<((samples+319)//320)[:,None]
    if (raw.shape!=(n,1500,384) or average.shape!=(n,50,384) or n not in (1,2,3) or raw.dtype!=torch.float32
            or average.dtype!=torch.float32 or not bool(torch.isfinite(raw).all()) or not bool(torch.isfinite(average).all())):
        raise ValueError('finite ordered native raw1500/average50 required')
    assignment=torch.zeros(n,dtype=torch.long,device=raw.device)
    positions=1+51*torch.arange(n,device=raw.device)[:,None]+torch.arange(50,device=raw.device)[None]
    result=dict(audio_raw=raw,audio_valid_frames=valid,audio_average=average,audio_assignment=assignment,audio_positions=positions)
    description=dict(version='native_single_whisper_local30_repool_v1',valid_samples=list(valid_samples),
        valid_frames_per_segment=valid.sum(-1).cpu().tolist(),**{k:tensor_fingerprint(v) for k,v in result.items()})
    return result,description


def regions(description,length,device):
    ids=description['option_ids'];offset=length-len(ids)
    if offset<52:raise ValueError('missing ordered native audio prefix')
    result=torch.full((1,length),-2,dtype=torch.long,device=device)
    result[:,offset:]=torch.tensor(ids,dtype=torch.long,device=device)
    return result


def extend(context,length):
    original=context['query_regions'];extra=length-original.shape[1]
    if extra<0:raise ValueError('cannot drop full original prompt')
    return dict(context,query_regions=torch.cat([original,torch.full((1,extra),-2,dtype=torch.long,device=original.device)],1))


def projector_reference(module,x):
    y=F.linear(x,module.linear1.weight)
    y=y+F.linear(F.gelu(y),module.linear2.weight)
    return F.layer_norm(y,(y.shape[-1],),module.layer_norm.weight,module.layer_norm.bias,module.layer_norm.eps)


def reference_delta(module,core1,entry,context,variant):
    """Independent dense head/token equations; no production weights/forward calls."""
    if variant not in registry.VARIANTS:raise ValueError('unknown branch variant')
    raw=context['audio_raw'];n=raw.shape[0];valid=context['audio_valid_frames'].reshape(n,50,30)
    average=context['audio_average'];delta=torch.zeros_like(entry)
    for s in range(n):
        b=int(context['audio_assignment'][s]);labels=context['query_regions'][b]
        idx=(labels>=-1).nonzero(as_tuple=True)[0];ids=sorted(set(labels[idx].tolist()))
        counts=valid[s].sum(-1);present=counts>0
        if not ids:continue
        states=core1[b,idx];normalized=states*torch.rsqrt(states.square().mean(-1,keepdim=True)+1e-5)*module.query_norm.weight
        queries=F.linear(normalized,module.q.weight).reshape(-1,4,32)
        keys=F.linear(raw[s],module.k.weight).reshape(50,30,4,32)
        heads=[]
        for h in range(4):
            score=(queries[:,h]@keys[:,:,h].reshape(1500,32).T/(32**.5)).reshape(-1,50,30)
            score=score.masked_fill(~valid[s][None],-torch.inf)
            score=torch.where(present[None,:,None],score,torch.zeros_like(score))
            heads.append(score.softmax(-1)*valid[s][None])
        dense=torch.stack(heads);regional=[];matches=[]
        for region in ids:
            chosen=labels[idx]==region;regional.append(dense[:,chosen].mean(1));scores=[]
            for h in range(4):
                window_mean=(keys[:,:,h]*valid[s][:,:,None]).sum(1)/counts.clamp_min(1)[:,None]
                scores.append((window_mean*queries[chosen,h].mean(0)).sum(-1)/(32**.5))
            matches.append(torch.stack(scores))
        choices=sum(i>=0 for i in ids)
        prior=raw.new_tensor([.5 if i==-1 and choices else .5/choices if i>=0 and -1 in ids else 1/choices if i>=0 else 1. for i in ids])
        match=torch.stack(matches)
        beta=(prior.log()[:,None,None]+module.fusion_scale[None,:,None]*match).softmax(0)
        weights=(torch.stack(regional)*beta[:,:,:,None]).sum(0)
        gate_regions=2*torch.sigmoid(module.window_gate_scale[None,:,None]*match+module.window_gate_bias[None,:,None])
        window_gate=(beta*gate_regions).sum(0).mean(0)*present
        if variant=='v2b':
            values=F.linear(raw[s],module.v.weight).reshape(50,30,4,96)
            uniform=valid[s]/counts.clamp_min(1)[:,None]
            pieces=[(values[:,:,h]*(weights[h]-uniform)[:,:,None]*valid[s][:,:,None]).sum(1) for h in range(4)]
            projected=F.linear(torch.cat(pieces,-1),module.o.weight)
            conditioned=average[s]+(counts/30)[:,None]*projected
        else:
            grouped=raw[s].reshape(50,30,384);probability=weights.mean(0)
            valid_mean=(grouped*valid[s][:,:,None]).sum(1)/counts.clamp_min(1)[:,None]
            attentive=(grouped*probability[:,:,None]).sum(1)
            conditioned=average[s]+(counts/30)[:,None]*(attentive-valid_mean)
        difference=projector_reference(module.projector2,conditioned)-projector_reference(module.projector2,average[s])
        injected=module.gamma_logit.sigmoid()*window_gate[:,None]*difference
        if variant=='v2c':
            centered=torch.zeros_like(window_gate)
            if bool(present.any()):centered[present]=window_gate[present]-window_gate[present].mean()
            injected=injected+module.relevance_gamma_logit.sigmoid()*centered[:,None]*module.relevance_vector
        delta[b,context['audio_positions'][s]]=injected
    return delta
