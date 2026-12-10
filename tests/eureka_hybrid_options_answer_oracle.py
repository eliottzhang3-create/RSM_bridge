"""Independent effective-matrix QKV/RoPE/causal-softmax/FFN oracle, no cache API."""
import torch
from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import INNER_LAYERS,CORE_START,CORE_END


def linear(module,x,bank):
    weight = module.base.weight
    b = module.banks[bank]
    effective = weight+(b.lora_b@b.lora_a)*b.scale
    return torch.nn.functional.linear(x,effective,module.base.bias)


def norm(module,x):
    # Native Qwen3 RMS statistics use FP32 even for a FP64 fixture.
    y = x.float()
    y = y*torch.rsqrt(y.square().mean(-1,keepdim=True)+module.variance_epsilon)
    return module.weight*y.to(x.dtype)


def forward(dec,x,o,p,*,detach_prefix=False,stale_answer=False,answer_only=False):
    length = x.shape[1]
    boundary = p if answer_only else o
    positions = torch.arange(length,device=x.device)
    # Native RoPE frequency and trigonometry are FP32, independent of residual precision.
    freqs = dec.rotary_emb.inv_freq.float()[:,None]@positions.float()[None,:]
    phase = torch.cat((freqs.T,freqs.T),-1)
    cos,sin = phase.cos().to(x.dtype)[None,None],phase.sin().to(x.dtype)[None,None]
    prefixes = {}

    def attention(layer,z,start,bank,prefix=None):
        attn = layer.self_attn
        b,t,_ = z.shape
        q = linear(attn.q_proj,z,bank).reshape(b,t,-1,attn.head_dim).transpose(1,2)
        k = linear(attn.k_proj,z,bank).reshape(b,t,-1,attn.head_dim).transpose(1,2)
        v = linear(attn.v_proj,z,bank).reshape(b,t,-1,attn.head_dim).transpose(1,2)
        q,k = norm(attn.q_norm,q),norm(attn.k_norm,k)
        rotate = lambda a:torch.cat((-a[...,a.shape[-1]//2:],a[...,:a.shape[-1]//2]),-1)
        q = q*cos[:,:,start:]+rotate(q)*sin[:,:,start:]
        k = k*cos[:,:,start:]+rotate(k)*sin[:,:,start:]
        first = (k,v)
        if prefix is not None:
            if detach_prefix:prefix = tuple(a.detach() for a in prefix)
            k,v = [torch.cat((a,c),-2) for a,c in zip(prefix,(k,v))]
        groups = q.shape[1]//k.shape[1]
        kk,vv = k.repeat_interleave(groups,dim=1),v.repeat_interleave(groups,dim=1)
        score = q@kk.transpose(-1,-2)*attn.scaling
        allowed = positions[None,:] <= positions[start:,None]
        score = score.masked_fill(~allowed[None,None],float('-inf'))
        probability = torch.softmax(score,dim=-1,dtype=torch.float32).to(q.dtype)
        out = (probability@vv).transpose(1,2).reshape(b,t,-1)
        return linear(attn.o_proj,out,bank),first

    def block(i,h,start=0,bank='primary'):
        layer = dec.layers[i]
        extra,kv = attention(layer,norm(layer.input_layernorm,h),start,bank,prefixes.get(i) if start else None)
        z = h+extra
        if start == 0 and CORE_START <= i < CORE_END:
            prefixes[i] = tuple(a[:,:,:boundary] for a in kv)
        if i in INNER_LAYERS:
            second,_ = attention(layer,norm(layer.input_layernorm,z[:,o:]),o,'inner',
                tuple(a[:,:,:o] for a in kv))
            z = torch.cat((z[:,:o],z[:,o:]+dec.adapters.inner_gate_logits[str(i)].sigmoid()*second),1)
        a = norm(layer.post_attention_layernorm,z)
        mlp = layer.mlp
        ff = linear(mlp.down_proj,torch.nn.functional.silu(linear(mlp.gate_proj,a,bank))*linear(mlp.up_proj,a,bank),bank)
        return z+ff

    h = x
    for i in range(CORE_START):h = block(i,h)
    u1 = h[:,boundary:]
    for i in range(CORE_START,CORE_END):h = block(i,h)
    prefix,y1 = h[:,:boundary],h[:,boundary:]
    delta = y1-u1
    projected = delta@dec.adapters.reentry.weight.T
    rms = projected*torch.rsqrt(projected.square().mean(-1,keepdim=True)+dec.adapters.norm.eps)
    answer = u1+dec.adapters.beta_logits.sigmoid()*rms*dec.adapters.norm.weight+dec.adapters.step_embedding
    for i in range(CORE_START,CORE_END):answer = block(i,answer,boundary,'outer_g2')
    if stale_answer:answer = y1
    h = torch.cat((prefix,answer),1)
    for i in range(CORE_END,28):h = block(i,h)
    return norm(dec.norm,h)
