"""Per-option-token four-head retrieval; FP32 query RMSNorm and zero residual exit."""
import torch
from torch import nn


class QueryRMSNorm(nn.Module):
    def __init__(self,width):
        super().__init__();self.weight=nn.Parameter(torch.ones(width,dtype=torch.float32));self.eps=1e-5
    def forward(self,x):
        if x.dtype!=torch.float32:raise ValueError('query RMSNorm requires FP32')
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.weight


class AcousticRetrieval(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.query_norm=QueryRMSNorm(width)
        self.q=nn.Linear(width,128,bias=False,dtype=torch.float32)
        self.k=nn.Linear(384,128,bias=False,dtype=torch.float32)
        self.v=nn.Linear(384,128,bias=False,dtype=torch.float32)
        self.o=nn.Linear(128,width,bias=False,dtype=torch.float32)
        for layer in (self.q,self.k,self.v):nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(self.o.weight)

    def forward(self,core1,features,audio_mask,option_mask):
        if core1.dtype!=torch.float32 or features.dtype!=torch.float32:raise ValueError('acoustic retrieval requires FP32')
        if features.ndim!=3 or features.shape[0]!=core1.shape[0] or features.shape[-1]!=384:
            raise ValueError('aligned [B,A,384] acoustic features required')
        if audio_mask.dtype!=torch.bool or audio_mask.shape!=features.shape[:2] or not bool(audio_mask.any(-1).all()):
            raise ValueError('each sample requires nonempty acoustic mask')
        if option_mask.dtype!=torch.bool or option_mask.shape!=core1.shape[:2]:raise ValueError('aligned boolean option mask required')
        delta=torch.zeros_like(core1)
        # Keep all parameters in the graph even for an empty-query sample/rank.
        connected=sum(p.reshape(-1)[0]*0 for p in self.parameters())
        delta=delta+connected
        for b in range(core1.shape[0]):
            positions=option_mask[b].nonzero(as_tuple=True)[0]
            if positions.numel()==0:continue
            f=features[b,audio_mask[b]]
            q=self.q(self.query_norm(core1[b,positions])).reshape(-1,4,32).transpose(0,1)
            k=self.k(f).reshape(-1,4,32).transpose(0,1)
            v=self.v(f).reshape(-1,4,32).transpose(0,1)
            weights=torch.softmax((q@k.transpose(-1,-2))*(32**-.5),dim=-1)
            retrieved=(weights@v).transpose(0,1).reshape(-1,128)
            delta[b,positions]=self.o(retrieved)
        return delta


def pool_acoustic(raw,valid_samples):
    """Only the new path masks padding; native50 uses the original pooler."""
    if raw.ndim!=3 or raw.shape[1:]!=(1500,384) or raw.dtype!=torch.float32:
        raise ValueError('Whisper final [N,1500,384] FP32 required')
    if valid_samples.shape!=(raw.shape[0],) or valid_samples.dtype!=torch.long:
        raise ValueError('one integer effective sample count per segment required')
    if not bool(((valid_samples>0)&(valid_samples<=480000)).all()):raise ValueError('empty/invalid effective audio length')
    lengths=(valid_samples+319)//320
    mask=torch.arange(1500,device=raw.device)[None,:]<lengths[:,None]
    grouped=mask.reshape(-1,150,10)
    counts=grouped.sum(-1)
    values=(raw.reshape(-1,150,10,384)*grouped[:,:,:,None]).sum(2)/counts.clamp_min(1)[:,:,None]
    return values,counts>0


def pack_segments(features,mask,assignment,batch_size):
    if assignment.dtype!=torch.long or assignment.shape!=(features.shape[0],):raise ValueError('one sample assignment per segment required')
    if not bool(((assignment>=0)&(assignment<batch_size)).all()):raise ValueError('invalid segment sample assignment')
    groups=[(assignment==b).nonzero(as_tuple=True)[0] for b in range(batch_size)]
    if any(g.numel()==0 for g in groups):raise ValueError('each sample needs audio')
    maximum=max(g.numel() for g in groups)*150
    packed=features.new_zeros(batch_size,maximum,384);valid=mask.new_zeros(batch_size,maximum)
    for b,indices in enumerate(groups):
        n=indices.numel()*150
        packed[b,:n]=features[indices].reshape(n,384);valid[b,:n]=mask[indices].reshape(n)
    return packed,valid
