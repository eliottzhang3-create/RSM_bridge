"""Inference-only nested caches: first-main audio and current-main late context."""
import importlib
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel
from . import registry


def bank_name(model, g, repeat):
    if repeat == 1:
        return 'primary' if g == 1 else 'outer_g2'
    return f'inner_g{g}' if model == 'hybrid_attn2' else 'inner'


class PathLayer(DynamicLayer):
    def __init__(self, start, source):
        super().__init__()
        self.start, self.source, self.prefix = start, source, None

    def update(self, key_states, value_states, cache_kwargs=None):
        key,value = super().update(key_states,value_states,cache_kwargs)
        if self.start:
            if self.prefix is None:
                raise ValueError('nested path requires its own provenance-bound Prefix')
            return torch.cat((self.prefix[0],key),-2),torch.cat((self.prefix[1],value),-2)
        return key,value

    def get_seq_length(self, cache_position=None):
        return (0 if self.prefix is None else self.start)+super().get_seq_length(cache_position)


class NestedCache(DynamicCache):
    def __init__(self, model, answer_prefix_length):
        super().__init__()
        if model not in registry.MODELS or type(answer_prefix_length) is not int or answer_prefix_length <= 52:
            raise ValueError('registered model and explicit native colon boundary required')
        self.model,self.answer_prefix_length = model,answer_prefix_length
        self.schedule = registry.MODELS[model]['attentions']
        self.layers=[]
        mains={}
        for index,(i,g,r) in enumerate(self.schedule):
            if r == 1:
                start,source = (0,None) if g == 1 else (52,mains[(i,1)])
                mains[(i,g)] = index
            else:
                start = answer_prefix_length if i in registry.MODELS[model]['late'] else 52
                source = mains[(i,g)]
            self.layers.append(PathLayer(start,source))
        self.layout=tuple((layer.start,layer.source) for layer in self.layers)

    def __getitem__(self,index):
        layer=self.layers[index]
        if layer.prefix is not None and layer.keys is not None:
            return tuple(torch.cat((p,v),-2) for p,v in zip(layer.prefix,(layer.keys,layer.values)))
        return layer.keys,layer.values

    def __iter__(self):
        for i in range(len(self)): yield self[i]

    def audit(self,length):
        count=len(self.schedule)
        if (len(self)!=count or len({id(x) for x in self.layers})!=count
                or tuple(self.get_seq_length(i) for i in range(count))!=(length,)*count):
            raise ValueError('nested cache slot inventory or complete effective lengths differ')
        pointers=[]
        for index,layer in enumerate(self.layers):
            if (layer.start,layer.source)!=self.layout[index]:
                raise ValueError('nested Prefix source/boundary changed')
            if length==0:
                if layer.prefix is not None or layer.keys is not None or layer.values is not None:
                    raise ValueError('new generation requires an empty cache')
                continue
            for value in (layer.keys,layer.values):
                if value is None or value.ndim!=4 or value.shape[0]!=1 or value.shape[-2]!=length-layer.start or value.dtype!=torch.float32:
                    raise ValueError('nested path history shape/dtype differs')
                pointers.append(value.data_ptr())
            if layer.keys.shape!=layer.values.shape:
                raise ValueError('KV geometries differ')
            if layer.start:
                if layer.prefix is None or layer.source is None or not 0<=layer.source<index:
                    raise ValueError('nested Prefix provenance missing')
                source=self[layer.source]
                for prefix,original in zip(layer.prefix,source):
                    if (prefix.shape[-2]!=layer.start or prefix.dtype!=torch.float32
                            or not torch.equal(prefix,original[:,:,:layer.start])):
                        raise ValueError('nested Prefix differs from current same-layer/main source')
            elif layer.prefix is not None or layer.source is not None:
                raise ValueError('primary path cannot have a seeded Prefix')
        if len(pointers)!=len(set(pointers)):
            raise ValueError('logical path histories must not share storage')


class CacheSlot:
    def __init__(self,cache,logical,physical,initial):
        self.cache,self.logical,self.physical,self.initial,self.calls=cache,logical,physical,initial,0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:
            raise ValueError('wrong physical index or repeated logical KV update')
        self.calls+=1
        layer=self.cache.layers[self.logical]
        if layer.start and layer.prefix is None:
            if not self.initial:
                raise ValueError('Prefix may only be captured during prefill')
            source=self.cache[layer.source]
            if source[0] is None or source[0].shape[-2]<=layer.start:
                raise ValueError('main path must finish before its Prefix is captured')
            # Already post-RoPE. For outer2 late inner this is old audio plus
            # CURRENT outer2 main context, never outer1's complete context.
            layer.prefix=tuple(v[:,:,:layer.start].clone() for v in source)
        return self.cache.update(key,value,self.logical,cache_kwargs)


def causal_mask(positions,total,dtype):
    visible=torch.arange(total,device=positions.device)[None,:]<=positions[:,None]
    return torch.zeros((1,1,len(positions),total),device=positions.device,dtype=dtype).masked_fill(~visible[None,None],float('-inf'))


class CachedDecoder(LlamaModel):
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,answer_prefix_length=None,**kwargs):
        if self.training or self.gradient_checkpointing or torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('nested inference requires eval/FP32/no AMP or recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states') or set(kwargs)-{'output_attentions','output_hidden_states','return_dict'}:
            raise ValueError('unsupported nested inference argument')
        if (input_ids is None)==(inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        h=self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if h.dtype!=torch.float32 or h.shape[0]!=1 or h.shape[1]==0 or not (self.config.use_cache if use_cache is None else use_cache):
            raise ValueError('nonempty FP32 batch1 with cache required')
        cache=past_key_values
        if cache is None and answer_prefix_length is not None:
            cache=NestedCache(self._nested_eval_model,answer_prefix_length)
        if not isinstance(cache,NestedCache) or cache.model!=self._nested_eval_model:
            raise ValueError('fresh matching NestedCache and explicit answer boundary required')
        p,seen,q=cache.answer_prefix_length,cache.get_seq_length(),h.shape[1]
        cache.audit(seen)
        initial,total=seen==0,seen+q
        if ((answer_prefix_length is not None and answer_prefix_length!=p) or (initial and not 52<p<q)
                or (not initial and seen<=p) or total>self.config.max_position_embeddings):
            raise ValueError('native audio/context/space boundary or context length differs')
        if attention_mask is None or attention_mask.shape!=(1,total) or not bool((attention_mask==1).all()):
            raise ValueError('native unpadded mask must cover complete effective KV')
        positions=torch.arange(seen,total,device=h.device)
        if cache_position is not None and not torch.equal(cache_position,positions):
            raise ValueError('cache positions must be original contiguous positions')
        if position_ids is None: position_ids=positions[None]
        if not torch.equal(position_ids,positions[None]):
            raise ValueError('all nested paths must keep original global RoPE positions')
        spec=registry.MODELS[cache.model]
        adapters=importlib.import_module(spec['package']+'.adapters')
        rope=self.rotary_emb(h,position_ids); mask=causal_mask(positions,total,h.dtype)
        blocks,attentions,banks,ffns,gates,queries=[],[],[],[],[],[]

        def attend(i,g,r,x,start):
            offset=start if initial else 0
            slot=CacheSlot(cache,len(attentions),i,initial)
            bank=bank_name(cache.model,g,r); layer=self.layers[i]
            with adapters.lora_context(layer.self_attn,bank):
                out,_=layer.self_attn(layer.input_layernorm(x),attention_mask=mask[:,:,offset:],
                    position_ids=position_ids[:,offset:],past_key_value=slot,use_cache=True,
                    cache_position=positions[offset:],position_embeddings=tuple(v[:,offset:] for v in rope))
            if slot.calls!=1: raise ValueError('each nested attention must update exactly one slot')
            attentions.append((i,g,r));banks.append((i,bank));queries.append(x.shape[1])
            return out

        def block(i,x,g=1,start=0):
            z=x+attend(i,g,1,x,start)
            if i in spec['inner']:
                boundary=p if i in spec['late'] else 52
                local=boundary-start if initial else 0
                extra=attend(i,g,2,z[:,local:],boundary)
                key=f'layer{i}_g{g}'
                updated=z[:,local:]+self.adapters.inner_gate_logits[key].sigmoid()*extra
                z=torch.cat((z[:,:local],updated),1) if initial else updated
                gates.append((i,g))
            bank='primary' if g==1 else 'outer_g2'
            with adapters.lora_context(self.layers[i].mlp,bank):
                out=z+self.layers[i].mlp(self.layers[i].post_attention_layernorm(z))
            blocks.append((i,g));ffns.append((i,bank))
            return out

        for i in range(17): h=block(i,h)
        a=52 if initial else 0
        u1=h[:,a:]
        for i in range(17,28): h=block(i,h)
        audio_exit=h[:,:52] if initial else None
        text=self.adapters.enter(u1,h[:,a:])
        for i in range(17,28): text=block(i,text,2,52)
        h=torch.cat((audio_exit,text),1) if initial else text
        for i in range(28,32): h=block(i,h)
        h=self.norm(h)
        if not bool(torch.isfinite(h).all()): raise ValueError('nonfinite nested decoder output')
        self.last_block_trace,self.last_attention_trace,self.last_bank_trace=tuple(blocks),tuple(attentions),tuple(banks)
        self.last_ffn_trace,self.last_gate_trace,self.last_query_lengths=tuple(ffns),tuple(gates),tuple(queries)
        self.last_cache_lengths=tuple(cache.get_seq_length(i) for i in range(len(cache)))
        self.last_final_norm_calls,self.last_reentry_calls=1,1
        cache.audit(total); self.verify_execution()
        return BaseModelOutputWithPast(last_hidden_state=h,past_key_values=cache)

    def verify_execution(self):
        spec=registry.MODELS[self._nested_eval_model]
        expected_banks=tuple((i,bank_name(self._nested_eval_model,g,r)) for i,g,r in spec['attentions'])
        adapters=importlib.import_module(spec['package']+'.adapters')
        if (self.last_block_trace!=spec['blocks'] or self.last_attention_trace!=spec['attentions']
                or self.last_bank_trace!=expected_banks or self.last_gate_trace!=spec['inner_paths']
                or self.last_ffn_trace!=tuple((i,'primary' if g==1 else 'outer_g2') for i,g in spec['blocks'])
                or self.last_final_norm_calls!=1 or self.last_reentry_calls!=1
                or any(m.active_bank!='primary' for m in self.modules() if isinstance(m,adapters.MultiLoRALinear))):
            raise ValueError('nested attention/FFN/gate/bank/one-reentry/one-norm trajectory differs')


def enable(lm,model):
    from transformers import __version__
    spec=registry.MODELS[model]; training=importlib.import_module(spec['package']+'.recurrent')
    contract=importlib.import_module(spec['package']+'.contract'); adapters=importlib.import_module(spec['package']+'.adapters')
    d=lm.model
    if (__version__!='4.54.1' or type(d) is not training.RecurrentDecoder or len(d.layers)!=32
            or contract.BLOCK_SCHEDULE!=spec['blocks'] or contract.ATTENTION_SCHEDULE!=spec['attentions']
            or set(d.adapters.inner_gate_logits)!={f'layer{i}_g{g}' for i,g in spec['inner_paths']}):
        raise ValueError('corresponding schema10/11 decoder and exact registered trajectories required')
    for i,layer in enumerate(d.layers):
        if layer.self_attn.layer_idx!=i: raise ValueError('physical layer index differs')
        for parent,name in adapters.LORA_TARGETS:
            m=getattr(getattr(layer,parent),name); wanted={'primary'}
            if 17<=i<28: wanted.add('outer_g2')
            if i in spec['inner'] and parent=='self_attn':
                wanted.add(bank_name(model,1,2))
                if 17<=i<28: wanted.add(bank_name(model,2,2))
            if not isinstance(m,adapters.MultiLoRALinear) or set(m.banks)!=wanted or m.active_bank!='primary':
                raise ValueError('exclusive nested LoRA bank inventory differs')
    before={n:id(p) for n,p in lm.named_parameters()}; keys=set(lm.state_dict())
    d.__class__=CachedDecoder; d._nested_eval_model=model
    lm.config.use_cache=True;lm.generation_config.use_cache=True
    if before!={n:id(p) for n,p in lm.named_parameters()} or keys!=set(lm.state_dict()):
        raise ValueError('cache adaptation changed Parameter objects or state keys')
    return d
