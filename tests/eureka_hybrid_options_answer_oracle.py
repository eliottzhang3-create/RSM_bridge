"""Independent dense effective-QKV/RoPE/FFN two-exit oracle, no cache API."""
import torch
from eureka_s2_l9_15attn2_l18_26x2_options_answer.contract import CORE_START,CORE_END


def linear(module,x,bank):
    weight = module.base.weight
    for name in (('primary','pass2') if bank == 'pass2' else (bank,)):
        b = module.banks[name]
        weight = weight+(b.lora_b@b.lora_a)*b.scale
    return torch.nn.functional.linear(x,weight,module.base.bias)


def norm(module,x):
    y = x.float()
    y = y*torch.rsqrt(y.square().mean(-1,keepdim=True)+module.variance_epsilon)
    return module.weight*y.to(x.dtype)


def forward(dec,x,audio_mask,*,detach_audio=False,wrong_delta=False):
    length = x.shape[1]
    positions = torch.arange(length,device=x.device)
    ap = positions[audio_mask[0]];tp = positions[~audio_mask[0]]
    freqs = dec.rotary_emb.inv_freq.float()[:,None]@positions.float()[None,:]
    phase = torch.cat((freqs.T,freqs.T),-1)
    cos,sin = phase.cos().to(x.dtype)[None,None],phase.sin().to(x.dtype)[None,None]
    saved = {}

    def block(i,h,bank='primary',repeat=False):
        layer = dec.layers[i];attn = layer.self_attn
        query = tp if repeat else positions
        z = norm(layer.input_layernorm,h);b,t,_ = z.shape
        q = linear(attn.q_proj,z,bank).reshape(b,t,-1,attn.head_dim).transpose(1,2)
        k = linear(attn.k_proj,z,bank).reshape(b,t,-1,attn.head_dim).transpose(1,2)
        v = linear(attn.v_proj,z,bank).reshape(b,t,-1,attn.head_dim).transpose(1,2)
        q,k = norm(attn.q_norm,q),norm(attn.k_norm,k)
        rotate = lambda a:torch.cat((-a[...,a.shape[-1]//2:],a[...,:a.shape[-1]//2]),-1)
        q = q*cos[:,:,query]+rotate(q)*sin[:,:,query]
        k = k*cos[:,:,query]+rotate(k)*sin[:,:,query]
        if repeat:
            pk,pv = saved[i]
            if detach_audio:pk,pv = pk.detach(),pv.detach()
            # Explicit per-position construction independent of index_copy/cache.
            mapping = {int(p):j for j,p in enumerate(tp)}
            amap = {int(p):j for j,p in enumerate(ap)}
            k = torch.stack([pk[:,:,amap[j]] if j in amap else k[:,:,mapping[j]] for j in range(length)],-2)
            v = torch.stack([pv[:,:,amap[j]] if j in amap else v[:,:,mapping[j]] for j in range(length)],-2)
        elif CORE_START <= i < CORE_END:
            saved[i] = k[:,:,ap],v[:,:,ap]
        groups = q.shape[1]//k.shape[1]
        score = q@k.repeat_interleave(groups,dim=1).transpose(-1,-2)*attn.scaling
        score = score.masked_fill(~(positions[None,:] <= query[:,None])[None,None],float('-inf'))
        prob = torch.softmax(score,dim=-1,dtype=torch.float32).to(q.dtype)
        out = (prob@v.repeat_interleave(groups,dim=1)).transpose(1,2).reshape(b,t,-1)
        z = h+linear(attn.o_proj,out,bank)
        a = norm(layer.post_attention_layernorm,z);mlp=layer.mlp
        return z+linear(mlp.down_proj,torch.nn.functional.silu(linear(mlp.gate_proj,a,bank))*linear(mlp.up_proj,a,bank),bank)

    h=x
    for i in range(CORE_START):h=block(i,h)
    u=h[:,tp]
    for i in range(CORE_START,CORE_END):h=block(i,h)
    fixed_audio=h[:,ap];anchors=[h]
    for t in (2,):
        delta=h[:,tp]-u
        a=dec.adapters
        z=delta@a.reentry.weight.T
        normalized=z*torch.rsqrt(z.square().mean(-1,keepdim=True)+a.norm.eps)*a.norm.weight
        u=(h[:,tp] if wrong_delta else u)+a.beta_logits[f'pass{t}'].sigmoid()*normalized+a.step_biases[f'pass{t}']
        cur=u
        for i in range(CORE_START,CORE_END):cur=block(i,cur,f'pass{t}',True)
        mapping={int(p):j for j,p in enumerate(tp)};amap={int(p):j for j,p in enumerate(ap)}
        h=torch.stack([fixed_audio[:,amap[j]] if j in amap else cur[:,mapping[j]] for j in range(length)],1)
        anchors.append(h)
    result=[]
    for h in anchors:
        for i in range(CORE_END,28):h=block(i,h)
        result.append(norm(dec.norm,h))
    return result
