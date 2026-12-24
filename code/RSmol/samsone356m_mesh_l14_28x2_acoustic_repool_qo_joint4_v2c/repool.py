"""V2-A retrieval plus independently gated, centered window relevance feedback."""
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
        self.fusion_scale=nn.Parameter(torch.zeros(4,dtype=torch.float32))
        self.window_gate_scale=nn.Parameter(torch.zeros(4,dtype=torch.float32))
        self.window_gate_bias=nn.Parameter(torch.zeros(4,dtype=torch.float32))
        self.projector2=deepcopy(projector).float()
        for m in self.projector2.modules():
            if isinstance(m,nn.Dropout):m.p=0.
        self.force_uniform=False  # explicit diagnostic control, never a training option
        self.force_prior=False
        self.force_unit_window_gate=False
        # Separate diagnostics, not training CLI options; keep both paths connected.
        self.force_no_detail=False
        self.force_no_relevance=False
        # Independent CPU generator leaves common initialization and global RNG intact.
        generator=torch.Generator(device='cpu').manual_seed(REPOOL['relevance_init_seed'])
        self.relevance_vector=nn.Parameter(torch.randn(width,generator=generator,dtype=torch.float32,
            device='cpu')*REPOOL['relevance_vector_init_std'])
        self.relevance_gamma_logit=nn.Parameter(torch.tensor(REPOOL['relevance_gamma_logit_init'],dtype=torch.float32))
        self.last_audit={}

    def weights(self,states,regions,keys,valid):
        """Keep region/head probabilities until window-conditioned region fusion."""
        counts=valid.sum(-1);present=counts>0
        ids=sorted(set(regions[regions>=-1].tolist()))
        if not ids:return keys.new_zeros(50,30),keys.new_zeros(50),False,None
        distributions=[];scores_by_region=[]
        window_key=(keys*valid[None,:,:,None]).sum(2)/counts.clamp_min(1)[None,:,None]
        for region in ids:
            positions=(regions==region).nonzero(as_tuple=True)[0]
            total=keys.new_zeros(4,50,30);qsum=keys.new_zeros(4,32)
            for chunk in positions.split(REPOOL['query_chunk']):
                q=self.q(self.query_norm(states[chunk])).reshape(-1,4,32).transpose(0,1)
                qsum=qsum+q.sum(1)
                scores=torch.einsum('hqd,hjtd->hqjt',q,keys)*(32**-.5)/REPOOL['temperature']
                scores=scores.masked_fill(~valid[None,None],-torch.inf)
                scores=torch.where(present[None,None,:,None],scores,torch.zeros_like(scores))
                probabilities=torch.softmax(scores,-1)*valid[None,None]
                total=total+probabilities.sum(1)
            distributions.append(total/positions.numel())
            scores_by_region.append(torch.einsum('hd,hjd->hj',qsum/positions.numel(),window_key)*(32**-.5))
        # Priors depend on presence and region type, never on candidate index/gold.
        has_question=-1 in ids;choices=sum(r>=0 for r in ids)
        prior=keys.new_tensor([REPOOL['question_weight'] if r==-1 and choices else
            (1-REPOOL['question_weight'])/choices if r>=0 and has_question else
            1./choices if r>=0 else 1. for r in ids])
        score=torch.stack(scores_by_region)  # [region,head,window], no query-token dimension
        logits=prior.log()[:,None,None]+self.fusion_scale[None,:,None]*score
        beta=torch.softmax(logits,dim=0)
        if self.force_prior:beta=prior[:,None,None].expand_as(score)
        result=(beta[:,:,:,None]*torch.stack(distributions)).sum(0).mean(0)
        region_gate=2*torch.sigmoid(self.window_gate_scale[None,:,None]*score+self.window_gate_bias[None,:,None])
        window_gate=(beta*region_gate).sum(0).mean(0)*present
        if self.force_unit_window_gate:window_gate=present.to(keys.dtype)
        if self.force_uniform:result=valid.to(keys.dtype)/counts.clamp_min(1)[:,None]
        details=dict(scores=score,beta=beta,prior=prior,regions=torch.tensor(ids,device=keys.device))
        return result,window_gate,True,details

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
        probabilities=[];active=[];window_gates=[];fusion=[]
        for s in range(n):
            b=int(assignment[s]);p,wgate,has_query,details=self.weights(core1[b],regions[b],keys[s],valid[s])
            probabilities.append(p);active.append(has_query);window_gates.append(wgate);fusion.append(details)
        weights=torch.stack(probabilities)
        window_gate=torch.stack(window_gates)
        valid_mean=(grouped*valid[:,:,:,None]).sum(2)/counts.clamp_min(1)[:,:,None]
        attention=(grouped*weights[:,:,:,None]).sum(2)
        enabled=torch.tensor(active,device=raw.device,dtype=raw.dtype)[:,None,None]
        conditioned=average+enabled*(counts.to(raw.dtype)/30)[:,:,None]*(attention-valid_mean)
        native_mask=torch.ones((n,50),device=raw.device,dtype=torch.long)
        zavg,_=self.projector2(average,native_mask)
        zattn,_=self.projector2(conditioned,native_mask)
        difference=zattn-zavg;gate=torch.sigmoid(self.gamma_logit)
        detail=gate*window_gate[:,:,None]*difference
        real=(counts>0)&torch.tensor(active,device=raw.device)[:,None]
        # Center each segment independently. Padding and empty Query never enter
        # the denominator; keep the mean differentiable so all gates interact.
        valid_gate=window_gate*real
        mean_gate=valid_gate.sum(-1,keepdim=True)/real.sum(-1,keepdim=True).clamp_min(1)
        centered_gate=(window_gate-mean_gate)*real
        relevance_gate=torch.sigmoid(self.relevance_gamma_logit)
        relevance=relevance_gate*centered_gate[:,:,None]*self.relevance_vector
        if self.force_no_detail:detail=detail*0
        if self.force_no_relevance:relevance=relevance*0
        injected=detail+relevance
        x_audio=[]
        for s in range(n):
            b=int(assignment[s]);delta[b,positions[s]]=injected[s]+connected
            x_audio.append(entry[b,positions[s]])
        x_audio=torch.stack(x_audio)
        with torch.no_grad():
            x_rms=x_audio.square().mean(-1).sqrt();d_rms=difference.square().mean(-1).sqrt();i_rms=injected.square().mean(-1).sqrt()
            ratio=i_rms/x_rms.clamp_min(1e-12);r=ratio[real];v=real.sum().to(torch.float64)
            stats=torch.stack([v,x_rms[real].double().sum(),d_rms[real].double().sum(),i_rms[real].double().sum(),r.double().sum(),
                (r<1e-4).sum().double(),((r>=1e-4)&(r<1e-3)).sum().double(),((r>=1e-3)&(r<1e-2)).sum().double(),
                ((r>=1e-2)&(r<.1)).sum().double(),(r>=.1).sum().double(),gate.double()*v])
            g=window_gate[real].double()
            # Sums/counts only: exact active-rank aggregation without storing dense query/frame maps.
            dynamic=raw.new_zeros(14,dtype=torch.float64)
            dynamic[:6]=torch.stack([g.sum(),g.square().sum(),(g<.5).sum(),((g>=.5)&(g<1)).sum(),
                ((g>=1)&(g<1.5)).sum(),(g>=1.5).sum()])
            for s,info in enumerate(fusion):
                if info is None:continue
                keep=real[s];beta=info['beta'][:,:,keep].double();prior=info['prior'].double()
                safe=beta.clamp_min(1e-300)
                dynamic[6]+=-(beta*safe.log()).sum(0).mean(0).sum()
                dynamic[7]+=(beta*(safe.log()-prior.log()[:,None,None])).sum(0).mean(0).sum()
                q=info['regions']==-1
                dynamic[8]+=beta[q].sum(0).mean(0).sum()
                dynamic[9]+=beta[~q].sum(0).mean(0).sum()
                dynamic[10]+=beta.max(0).values.mean(0).sum()
                score=info['scores'][:,:,keep].double()
                dynamic[11]+=score.numel();dynamic[12]+=score.sum();dynamic[13]+=score.square().sum()
            detail_rms=detail.square().mean(-1).sqrt();rel_rms=relevance.square().mean(-1).sqrt()
            detail_relative=detail_rms/x_rms.clamp_min(1e-12);rel_relative=rel_rms/x_rms.clamp_min(1e-12)
            pair=real&(detail_rms>1e-12)&(rel_rms>1e-12)
            cosine=(detail*relevance).mean(-1)/(detail_rms*rel_rms).clamp_min(1e-24)
            amplitude=detail_rms+rel_rms;nonzero=real&(amplitude>1e-12)
            cancellation=i_rms/amplitude.clamp_min(1e-12)
            center=centered_gate[real].double()
            feedback=torch.stack([detail_rms[real].double().sum(),rel_rms[real].double().sum(),
                detail_relative[real].double().sum(),rel_relative[real].double().sum(),
                center.sum(),center.square().sum(),center.abs().sum(),cosine[pair].double().sum(),pair.sum().double(),
                cancellation[nonzero].double().sum(),nonzero.sum().double(),relevance_gate.double()*v,
                self.relevance_vector.square().mean().sqrt().double()*v,((rel_rms>1e-12)&real).sum().double()])
            stats=torch.cat([stats,dynamic,feedback])
        self.last_audit={k:v.detach().cpu().clone() for k,v in dict(weights=weights,conditioned=conditioned,
            difference=difference,injected=injected,counts=counts,gate=gate,window_gate=window_gate,
            detail_injected=detail,relevance_injected=relevance,centered_gate=centered_gate,mean_window_gate=mean_gate,
            relevance_gate=relevance_gate,relevance_vector=self.relevance_vector,active_windows=real).items()} if audit else {}
        if audit:self.last_audit['fusion']=[{k:v.detach().cpu().clone() for k,v in info.items()} if info is not None else None for info in fusion]
        return delta,stats
