"""50 logical KV slots: native32 plus two independent nine-layer Prefix loops."""
import torch
from transformers.cache_utils import DynamicCache,DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel
from samsone356m_s2_l10_18x2_l20_28x2_delta.adapters import MultiLoRALinear,LORA_TARGETS,lora_context
from . import registry


class PathLayer(DynamicLayer):
    def __init__(self,start,source):
        super().__init__()
        self.start,self.source,self.prefix=start,source,None

    def update(self,key_states,value_states,cache_kwargs=None):
        key,value=super().update(key_states,value_states,cache_kwargs)
        if not self.start:return key,value
        if self.prefix is None:raise ValueError('repeated path requires this stage/layer first-pass Prefix')
        return torch.cat((self.prefix[0],key),-2),torch.cat((self.prefix[1],value),-2)

    def get_seq_length(self,cache_position=None):
        return (self.start if self.prefix is not None else 0)+super().get_seq_length(cache_position)


class DualStageCache(DynamicCache):
    def __init__(self,options_prefix_length):
        super().__init__()
        if type(options_prefix_length) is not int or options_prefix_length<=52:
            raise ValueError('explicit whole-prompt Question/Options boundary required')
        self.options_prefix_length=options_prefix_length
        self.layers=[];first={}
        for i,bank,start in registry.BLOCK_SCHEDULE:
            if bank=='primary':
                first[i]=len(self.layers);source=None
            else:source=first[i]
            self.layers.append(PathLayer(options_prefix_length if start=='options' else start,source))
        self.layout=tuple((x.start,x.source) for x in self.layers)

    def __getitem__(self,index):
        layer=self.layers[index]
        if layer.prefix is not None and layer.keys is not None:
            return tuple(torch.cat((p,v),-2) for p,v in zip(layer.prefix,(layer.keys,layer.values)))
        return layer.keys,layer.values

    def __iter__(self):
        for i in range(len(self)):yield self[i]

    def audit(self,length):
        if (len(self)!=50 or len({id(x) for x in self.layers})!=50
                or tuple(self.get_seq_length(i) for i in range(50))!=(length,)*50):
            raise ValueError('50 independent stage slots must have equal effective sequence lengths')
        pointers=[]
        for index,layer in enumerate(self.layers):
            if (layer.start,layer.source)!=self.layout[index]:raise ValueError('stage Prefix source/boundary changed')
            if length==0:
                if layer.prefix is not None or layer.keys is not None or layer.values is not None:
                    raise ValueError('new generation requires every slot empty')
                continue
            for value in (layer.keys,layer.values):
                if value is None or value.ndim!=4 or value.shape[0]!=1 or value.dtype!=torch.float32 or value.shape[-2]!=length-layer.start:
                    raise ValueError('stage history KV shape/dtype/length differs')
                pointers.append(value.data_ptr())
            if layer.keys.shape!=layer.values.shape:raise ValueError('KV shape mismatch')
            if layer.start:
                if layer.prefix is None or layer.source is None or not 0<=layer.source<index:
                    raise ValueError('first-pass Prefix provenance missing')
                for prefix,source in zip(layer.prefix,self[layer.source]):
                    if prefix.dtype!=torch.float32 or prefix.shape!=source[:,:,:layer.start].shape or not torch.equal(prefix,source[:,:,:layer.start]):
                        raise ValueError('stage Prefix differs from its own first-pass physical layer')
            elif layer.prefix is not None or layer.source is not None:
                raise ValueError('primary history cannot be seeded from another path')
        if len(set(pointers))!=len(pointers):raise ValueError('independent path histories share storage')


class CacheSlot:
    def __init__(self,cache,logical,physical,initial):
        self.cache,self.logical,self.physical,self.initial,self.calls=cache,logical,physical,initial,0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:raise ValueError('wrong physical index or repeated logical KV update')
        self.calls+=1;layer=self.cache.layers[self.logical]
        if layer.start and layer.prefix is None:
            if not self.initial:raise ValueError('Prefix must be captured exactly during prefill')
            source=self.cache[layer.source]
            if source[0] is None or source[0].shape[-2]<=layer.start:raise ValueError('first pass must finish before Prefix capture')
            layer.prefix=tuple(v[:,:,:layer.start].clone() for v in source)
        return self.cache.update(key,value,self.logical,cache_kwargs)


def causal_mask(positions,total,dtype):
    visible=torch.arange(total,device=positions.device)[None,:]<=positions[:,None]
    return torch.zeros((1,1,len(positions),total),device=positions.device,dtype=dtype).masked_fill(~visible[None,None],float('-inf'))


class CachedDecoder(LlamaModel):
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,options_prefix_length=None,**kwargs):
        if self.training or self.gradient_checkpointing or torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('schema12 requires eval/FP32/no AMP or activation recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states') or set(kwargs)-{'output_attentions','output_hidden_states','return_dict'}:
            raise ValueError('unsupported dual-stage inference argument')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('exactly one input representation required')
        h=self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if h.dtype!=torch.float32 or h.shape[0]!=1 or h.shape[1]==0 or not (self.config.use_cache if use_cache is None else use_cache):
            raise ValueError('nonempty FP32 batch1 with cache required')
        cache=past_key_values
        if cache is None and options_prefix_length is not None:cache=DualStageCache(options_prefix_length)
        if not isinstance(cache,DualStageCache):raise ValueError('fresh matching50-slot cache and explicit Options boundary required')
        p,seen,q=cache.options_prefix_length,cache.get_seq_length(),h.shape[1]
        cache.audit(seen);initial,total=seen==0,seen+q
        if ((options_prefix_length is not None and p!=options_prefix_length) or (initial and not 52<p<q)
                or (not initial and p>=seen) or total>self.config.max_position_embeddings):
            raise ValueError('audio/Question/Options geometry or context length differs')
        if attention_mask is None or attention_mask.shape!=(1,total) or not bool((attention_mask==1).all()):
            raise ValueError('native unpadded mask must cover whole effective history')
        positions=torch.arange(seen,total,device=h.device)
        if cache_position is not None and not torch.equal(cache_position,positions):raise ValueError('cache positions must be original contiguous positions')
        if position_ids is None:position_ids=positions[None]
        if not torch.equal(position_ids,positions[None]):raise ValueError('both stages must keep original global RoPE positions')
        rope=self.rotary_emb(h,position_ids);mask=causal_mask(positions,total,h.dtype)
        trace,queries,reentries=[],[],[]

        def block(i,x,bank='primary',start=0):
            slot=CacheSlot(cache,len(trace),i,initial);offset=start if initial else 0
            with lora_context(self.layers[i],bank):
                out=self.layers[i](x,attention_mask=mask[:,:,offset:],position_ids=position_ids[:,offset:],
                    past_key_value=slot,use_cache=True,cache_position=positions[offset:],position_embeddings=tuple(v[:,offset:] for v in rope))
            if slot.calls!=1:raise ValueError('each logical path must update exactly once')
            trace.append((i,bank,'options' if start==p else start));queries.append(x.shape[1])
            return out

        def stage(name,begin,end,h,boundary):
            local=boundary if initial else 0;u1=h[:,local:]
            for i in range(begin,end):h=block(i,h)
            prefix_exit=h[:,:boundary] if initial else None
            target=getattr(self.adapters,name).enter(u1,h[:,local:]);reentries.append(name)
            for i in range(begin,end):target=block(i,target,name+'_loop',boundary)
            return torch.cat((prefix_exit,target),1) if initial else target

        for i in range(9):h=block(i,h)
        h=stage('stage1',9,18,h,52)
        h=block(18,h)
        h=stage('stage2',19,28,h,p)
        for i in range(28,32):h=block(i,h)
        h=self.norm(h)
        if not bool(torch.isfinite(h).all()):raise ValueError('nonfinite dual-stage output')
        self.last_block_trace,self.last_query_lengths,self.last_reentry_stages=tuple(trace),tuple(queries),tuple(reentries)
        self.last_cache_lengths=tuple(cache.get_seq_length(i) for i in range(50));self.last_final_norm_calls=1
        cache.audit(total);self.verify_execution()
        return BaseModelOutputWithPast(last_hidden_state=h,past_key_values=cache)

    def verify_execution(self):
        if (self.last_block_trace!=registry.BLOCK_SCHEDULE or self.last_reentry_stages!=('stage1','stage2')
                or self.last_final_norm_calls!=1 or any(m.active_bank!='primary' for m in self.modules() if isinstance(m,MultiLoRALinear))):
            raise ValueError('50-block/two independent reentries/three exclusive banks/one norm trajectory differs')


def enable(lm):
    from transformers import __version__
    from samsone356m_s2_l10_18x2_l20_28x2_delta import recurrent,contract
    d=lm.model
    if __version__!='4.54.1' or type(d) is not recurrent.RecurrentDecoder or len(d.layers)!=32 or contract.BLOCK_SCHEDULE!=registry.BLOCK_SCHEDULE:
        raise ValueError('exact schema12 v2 training decoder/trajectory required')
    if set(d.adapters._modules)!={'stage1','stage2'} or {id(v) for v in d.adapters.stage1.parameters()} & {id(v) for v in d.adapters.stage2.parameters()}:
        raise ValueError('two independent stage reentry modules required')
    for i,layer in enumerate(d.layers):
        if layer.self_attn.layer_idx!=i:raise ValueError('physical layer index changed')
        wanted={'primary'}
        if 9<=i<18:wanted.add('stage1_loop')
        if 19<=i<28:wanted.add('stage2_loop')
        for parent,name in LORA_TARGETS:
            m=getattr(getattr(layer,parent),name)
            if not isinstance(m,MultiLoRALinear) or set(m.banks)!=wanted or m.active_bank!='primary':raise ValueError('stage LoRA inventory differs')
    before={n:id(p) for n,p in lm.named_parameters()};keys=set(lm.state_dict())
    d.__class__=CachedDecoder;lm.config.use_cache=True;lm.generation_config.use_cache=True
    if before!={n:id(p) for n,p in lm.named_parameters()} or keys!=set(lm.state_dict()):raise ValueError('cache adaptation changed Parameters or state keys')
    return d
