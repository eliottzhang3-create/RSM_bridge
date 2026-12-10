"""Independent effective projection/QKV/RoPE/softmax/FFN/delta formula oracle."""
import torch
from torch.nn import functional as F
def literal_reference(decoder, inputs, attention, p, selected_layers=(), path="baseline"):
    """Independent effective matrices, explicit softmax, nested KV and residuals."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    pos = (attention.long().cumsum(-1)-1).clamp_min(0)
    cos,sin = decoder.rotary_emb(inputs,pos)
    width,batch=inputs.shape[1],inputs.shape[0]
    visible=torch.tensor([[[bool(attention[b,k]) and k<=q if bool(attention[b,q]) else k==q
        for k in range(width)] for q in range(width)] for b in range(batch)],device=inputs.device)
    selected={9,12,13,14,16,17,18,21,22,23,24,25,26,27,28,29,30}
    audio,full_prefix={},{}
    def norm(module,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+module.variance_epsilon)*module.weight
    def project(module,x,bank):
        weight=module.banks[bank]
        return F.linear(x,module.base.weight,module.base.bias)+F.linear(F.linear(x,weight.lora_a),weight.lora_b)*weight.scale
    def att(i,x,bank,start,prefix=None):
        layer=decoder.layers[i];m=layer.self_attn;d=m.head_dim;length=x.shape[1]
        z=norm(layer.input_layernorm,x)
        q=project(m.q_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        k=project(m.k_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        v=project(m.v_proj,z,bank).view(batch,length,-1,d).transpose(1,2)
        q,k=apply_rotary_pos_emb(q,k,cos[:,start:],sin[:,start:])
        if prefix is not None:k,v=torch.cat((prefix[0],k),-2),torch.cat((prefix[1],v),-2)
        kv=k,v
        k=k.repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        v=v.repeat_interleave(q.shape[1]//v.shape[1],dim=1)
        logical=i+1+(11 if i>=28 or bank in ('outer_g2','inner_g2') else 0)
        allowed=visible[:,None,start:].clone()
        if logical in selected_layers and path!='baseline':
            queries=list(range(54,57)) if path=='audio_to_options' else [width-1]
            keys=list(range(1,51)) if path=='audio_to_options' else list(range(54,57))
            for query in queries:
                if query>=start:
                    allowed[:,:,query-start,keys]=False
        prob=((q@k.transpose(-1,-2))*d**-.5).masked_fill(~allowed,float('-inf')).softmax(-1)
        return project(m.o_proj,(prob@v).transpose(1,2).reshape_as(x),bank),kv
    def block(i,x,g=1,start=0):
        bank='primary' if g==1 else 'outer_g2'
        out,kv=att(i,x,bank,start,audio.get(i) if g==2 else None)
        z=(x+out)*attention[:,start:,None]
        if g==1 and 17<=i<28:
            audio[i]=tuple(v[:,:,:52] for v in kv)

        if i in selected:
            boundary=p if i>=24 else 52
            prefix=tuple(v[:,:,:boundary] for v in kv)
            if g==1:full_prefix[i]=prefix


            extra,_=att(i,z[:,boundary-start:],f'inner_g{g}',boundary,prefix)
            gate=decoder.adapters.inner_gate_logits[f'layer{i}_g{g}'].sigmoid()
            updated=(z[:,boundary-start:]+gate*extra)*attention[:,boundary:,None]
            z=torch.cat((z[:,:boundary-start],updated),1)
        layer=decoder.layers[i];u=norm(layer.post_attention_layernorm,z);m=layer.mlp
        return (z+project(m.down_proj,F.silu(project(m.gate_proj,u,bank))*project(m.up_proj,u,bank),bank))*attention[:,start:,None]
    h=inputs*attention[:,:,None]
    for i in range(17):h=block(i,h)
    u1=h[:,52:]
    for i in range(17,28):h=block(i,h)
    audio_exit,y1=h[:,:52],h[:,52:]
    a=decoder.adapters;projected=F.linear(y1-u1,a.reentry.weight)
    normed=projected*torch.rsqrt(projected.square().mean(-1,keepdim=True)+1e-5)*a.norm.weight
    text=(u1+a.beta_logits[0].sigmoid()*normed+a.step_embeddings[0])*attention[:,52:,None]
    for i in range(17,28):text=block(i,text,2,52)
    h=torch.cat((audio_exit,text),1)
    for i in range(28,32):h=block(i,h)
    return norm(decoder.norm,h)*attention[:,:,None]

