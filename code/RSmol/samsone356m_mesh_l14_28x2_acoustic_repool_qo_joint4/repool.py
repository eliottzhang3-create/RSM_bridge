"""Prompt-conditioned local30 pooling; independent copied P2; audio delta only."""
from copy import deepcopy
import torch
from torch import nn
from .contract import REPOOL


class QueryRMSNorm(nn.Module):
    def __init__(self,width):
        super().__init__();self.weight=nn.Parameter(torch.ones(width,dtype=torch.float32));self.eps=1e-5
    def forward(self,x):return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.weight


def frame_mask(valid_samples,device=None):
    if valid_samples.ndim!=1 or valid_samples.dtype!=torch.long or not bool(((valid_samples>0)&(valid_samples<=480000)).all()):
        raise ValueError('one actual nonempty sample length per audio segment required')
    return torch.arange(1500,device=device or valid_samples.device)[None,:]<((valid_samples+319)//320)[:,None]


class AcousticRepool(nn.Module):
    def __init__(self,width,projector):
        super().__init__()
        self.query_norm=QueryRMSNorm(width)
        self.q=nn.Linear(width,128,bias=False,dtype=torch.float32)
        self.k=nn.Linear(384,128,bias=False,dtype=torch.float32)
        nn.init.xavier_uniform_(self.q.weight);nn.init.xavier_uniform_(self.k.weight)
        self.gamma_logit=nn.Parameter(torch.tensor(REPOOL['gamma_logit_init'],dtype=torch.float32))
        self.projector2=deepcopy(projector).float()
        for m in self.projector2.modules():
            if isinstance(m,nn.Dropout):m.p=0.
        self.force_uniform=False  # explicit diagnostic control, never a training option
        self.last_audit={}

    def weights(self,states,regions,keys,valid):
        """Probability means: tokens within region, heads, then equal choices."""
        counts=valid.sum(-1);present=counts>0
        zero=keys.new_zeros(50,30)
        distributions={}
        for region in sorted(set(regions[regions>=-1].tolist())):
            positions=(regions==region).nonzero(as_tuple=True)[0]
            total=zero
            for chunk in positions.split(REPOOL['query_chunk']):
                q=self.q(self.query_norm(states[chunk])).reshape(-1,4,32).transpose(0,1)
                scores=torch.einsum('hqd,hjtd->hqjt',q,keys)*(32**-.5)/REPOOL['temperature']
                scores=scores.masked_fill(~valid[None,None],-torch.inf)
                scores=torch.where(present[None,None,:,None],scores,torch.zeros_like(scores))
                probabilities=torch.softmax(scores,-1)*valid[None,None]
                total=total+probabilities.sum((0,1))
            distributions[region]=total/(4*positions.numel())
        question=distributions.get(-1)
        choices=[v for k,v in distributions.items() if k>=0]
        options=torch.stack(choices).mean(0) if choices else None
        if question is not None and options is not None:result=REPOOL['question_weight']*question+(1-REPOOL['question_weight'])*options
        else:result=question if question is not None else options
        if result is None:return zero,False
        if self.force_uniform:result=valid.to(keys.dtype)/counts.clamp_min(1)[:,None]
        return result,True

    def forward(self,core1,entry,raw,valid_frames,average,assignment,positions,regions,*,audit=False):
        if core1.dtype!=torch.float32 or entry.dtype!=torch.float32 or raw.dtype!=torch.float32 or average.dtype!=torch.float32:
            raise ValueError('repool requires FP32 states/features')
        n=raw.shape[0]
        if raw.shape!=(n,1500,384) or average.shape!=(n,50,384) or n<1:raise ValueError('raw1500/native50 aligned segments required')
        if valid_frames.dtype!=torch.bool or valid_frames.shape!=(n,1500) or not bool(valid_frames.any(-1).all()):raise ValueError('valid frame mask required')
        if assignment.dtype!=torch.long or assignment.shape!=(n,) or not bool(((assignment>=0)&(assignment<core1.shape[0])).all()):raise ValueError('invalid segment assignment')
        if positions.dtype!=torch.long or positions.shape!=(n,50) or not bool(((positions>=0)&(positions<core1.shape[1])).all()):raise ValueError('invalid Audio positions')
        if regions.dtype!=torch.long or regions.shape!=core1.shape[:2] or bool((regions<-2).any()):raise ValueError('aligned query regions required')
        # Empty-query rows/ranks still connect every new parameter for DDP.
        connected=sum(p.reshape(-1)[0]*0 for p in self.parameters())
        delta=torch.zeros_like(core1)+connected
        valid=valid_frames.reshape(n,50,30);counts=valid.sum(-1)
        grouped=raw.reshape(n,50,30,384)
        keys=self.k(raw).reshape(n,50,30,4,32).permute(0,3,1,2,4)
        probabilities=[];active=[]
        for s in range(n):
            b=int(assignment[s]);p,has_query=self.weights(core1[b],regions[b],keys[s],valid[s])
            probabilities.append(p);active.append(has_query)
        weights=torch.stack(probabilities)
        valid_mean=(grouped*valid[:,:,:,None]).sum(2)/counts.clamp_min(1)[:,:,None]
        attention=(grouped*weights[:,:,:,None]).sum(2)
        enabled=torch.tensor(active,device=raw.device,dtype=raw.dtype)[:,None,None]
        conditioned=average+enabled*(counts.to(raw.dtype)/30)[:,:,None]*(attention-valid_mean)
        native_mask=torch.ones((n,50),device=raw.device,dtype=torch.long)
        zavg,_=self.projector2(average,native_mask)
        zattn,_=self.projector2(conditioned,native_mask)
        difference=zattn-zavg;gate=torch.sigmoid(self.gamma_logit)
        injected=gate*difference
        x_audio=[]
        for s in range(n):
            b=int(assignment[s]);delta[b,positions[s]]=injected[s]+connected
            x_audio.append(entry[b,positions[s]])
        x_audio=torch.stack(x_audio)
        with torch.no_grad():
            real=(counts>0)&torch.tensor(active,device=raw.device)[:,None]
            x_rms=x_audio.square().mean(-1).sqrt();d_rms=difference.square().mean(-1).sqrt();i_rms=injected.square().mean(-1).sqrt()
            ratio=i_rms/x_rms.clamp_min(1e-12);r=ratio[real];v=real.sum().to(torch.float64)
            stats=torch.stack([v,x_rms[real].double().sum(),d_rms[real].double().sum(),i_rms[real].double().sum(),r.double().sum(),
                (r<1e-4).sum().double(),((r>=1e-4)&(r<1e-3)).sum().double(),((r>=1e-3)&(r<1e-2)).sum().double(),
                ((r>=1e-2)&(r<.1)).sum().double(),(r>=.1).sum().double(),gate.double()*v])
        self.last_audit={k:v.detach().cpu().clone() for k,v in dict(weights=weights,conditioned=conditioned,
            difference=difference,injected=injected,counts=counts,gate=gate).items()} if audit else {}
        return delta,stats
