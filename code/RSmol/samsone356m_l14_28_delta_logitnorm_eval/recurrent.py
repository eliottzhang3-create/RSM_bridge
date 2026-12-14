"""62 complete independent KV histories for the trained schema103 raw-T3 path."""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8 import recurrent as training
from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.contract import SCHEDULE, CORE_START, CORE_END
from samsone356m_s2_l14_28x3_delta_logitnorm_lora_r8.adapters import BANKS, bank_context, audit as audit_adapters

SLOTS=len(SCHEDULE)


class FullSequenceCache(DynamicCache):
    def __init__(self):
        super().__init__()
        self.layers=[DynamicLayer() for _ in SCHEDULE]

    def audit(self,length):
        if (len(self)!=SLOTS or len({id(layer) for layer in self.layers})!=SLOTS
                or any(self.get_seq_length(i)!=length for i in range(SLOTS))):
            raise ValueError('all62 independent logical cache slots must have equal lengths')
        pointers=[]
        for layer in self.layers:
            if length==0:
                if layer.keys is not None or layer.values is not None:raise ValueError('initial cache must be empty')
                continue
            for value in (layer.keys,layer.values):
                if (value is None or value.ndim!=4 or value.shape[0]!=1 or value.shape[-2]!=length
                        or value.dtype!=torch.float32):raise ValueError('invalid full-history KV shape/dtype')
                pointers.append(value.data_ptr())
            if layer.keys.shape!=layer.values.shape:raise ValueError('KV geometry differs')
        if len(pointers)!=len(set(pointers)):raise ValueError('logical KV histories must not alias')


class CacheSlot:
    def __init__(self,cache,logical,physical):
        self.cache,self.logical,self.physical,self.calls=cache,logical,physical,0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:raise ValueError('wrong/repeated physical cache update')
        self.calls+=1
        return self.cache.update(key,value,self.logical,cache_kwargs)


class CachedDecoder(training.RecurrentDecoder):
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
            inputs_embeds=None,cache_position=None,use_cache=None,**kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):
            raise ValueError('schema103 inference requires eval/FP32/no AMP/no recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit read-only execution observers')
        if set(kwargs)-{'output_attentions','output_hidden_states','return_dict'}:
            raise ValueError('unsupported schema103 inference argument')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('specify exactly one input representation')
        hidden=self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.dtype!=torch.float32 or hidden.shape[0]!=1 or hidden.shape[1]==0:
            raise ValueError('nonempty FP32 batch1 required')
        if not (self.config.use_cache if use_cache is None else use_cache):
            raise ValueError('use original schema103 decoder for the independent no-cache reference')
        cache=FullSequenceCache() if past_key_values is None else past_key_values
        # HF4.54 creates a native empty DynamicCache before the first prefill.
        # Adopt only that pristine shell; populated foreign histories are invalid.
        if type(cache) is DynamicCache and all(layer.keys is None and layer.values is None for layer in cache.layers):
            cache=FullSequenceCache()
        if not isinstance(cache,FullSequenceCache):raise ValueError('dedicated complete62-slot cache required')
        seen=cache.get_seq_length();cache.audit(seen)
        total=seen+hidden.shape[1]
        if total>self.config.max_position_embeddings:raise ValueError('context exceeded; truncation forbidden')
        if (attention_mask is None or attention_mask.shape!=(1,total) or not bool((attention_mask==1).all())):
            raise ValueError('native unpadded batch1 attention mask must cover complete history')
        positions=torch.arange(seen,total,device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position,positions):
            raise ValueError('noncontiguous native cache positions')
        if position_ids is None:position_ids=positions[None,:]
        if not torch.equal(position_ids,positions[None,:]):raise ValueError('original global RoPE positions required')
        mask=create_causal_mask(config=self.config,input_embeds=hidden,attention_mask=attention_mask,
            cache_position=positions,past_key_values=cache,position_ids=position_ids)
        rope=self.rotary_emb(hidden,position_ids)
        audit_adapters(self)
        trace,adapters,reentries=[],[],[]

        def block(x,physical,bank=None):
            slot=CacheSlot(cache,len(trace),physical)
            values=dict(attention_mask=mask,position_ids=position_ids,past_key_value=slot,
                cache_position=positions,position_embeddings=rope)
            if CORE_START<=physical<CORE_END:
                with bank_context(self.layers[physical],bank):x=self.layers[physical](x,**values)
            else:x=self.layers[physical](x,**values)
            if slot.calls!=1:raise ValueError('each logical cache slot must update exactly once')
            trace.append(physical);adapters.append((physical,bank))
            return x

        for i in range(CORE_START):hidden=block(hidden,i)
        previous_input=hidden
        for t in range(3):
            bank=None if t==0 else BANKS[t-1]
            if bank is not None:
                # U_next uses the matching previous U/Y, with learned P/norm/b/e.
                next_input=self.reentry.enter(previous_input,hidden,bank)
                previous_input=next_input
                hidden=next_input
                reentries.append((bank,len(trace),CORE_START))
            for i in range(CORE_START,CORE_END):hidden=block(hidden,i,bank)
        for i in range(CORE_END,32):hidden=block(hidden,i)
        hidden=self.norm(hidden)
        self.last_layer_trace,self.last_adapter_trace=tuple(trace),tuple(adapters)
        self.last_gate_trace,self.last_reentry_trace=(2,3),tuple(reentries)
        self.last_final_norm_calls=1
        self.last_cache_trace=tuple(range(SLOTS))
        self.last_cache_lengths=tuple(cache.get_seq_length(i) for i in range(SLOTS))
        if (self.last_layer_trace!=SCHEDULE or self.last_reentry_trace!=(('pass2',28,13),('pass3',43,13))
                or not bool(torch.isfinite(hidden).all())):raise ValueError('invalid62-block delta T3 execution')
        audit_adapters(self);cache.audit(total)
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=cache)


def enable(lm):
    decoder=lm.model
    if type(decoder) is not training.RecurrentDecoder or len(decoder.layers)!=32 or SLOTS!=62:
        raise ValueError('requires trained32-layer schema103 L14-28x3 delta decoder')
    if any(layer.self_attn.layer_idx!=i for i,layer in enumerate(decoder.layers)):
        raise ValueError('original physical layer_idx changed')
    audit_adapters(decoder)
    before={n:id(p) for n,p in decoder.named_parameters()};keys=set(decoder.state_dict())
    decoder.__class__=CachedDecoder
    if before!={n:id(p) for n,p in decoder.named_parameters()} or keys!=set(decoder.state_dict()):
        raise ValueError('cache adaptation changed Parameters/state inventory')
    lm.config.use_cache=True;lm.generation_config.use_cache=True
    return decoder
