"""Inference-only fixed T3, 56 logical KV slots, original LoopQwen modules."""
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from samsone356m_s2_l14_25x3_loopedqwen import recurrent as training
from samsone356m_s2_l14_25x3_loopedqwen.adapters import lora_context, LoRALinear
from samsone356m_s2_l14_25x3_loopedqwen.contract import SCHEDULE


class CacheSlot:
    def __init__(self,cache,logical,physical):
        self.cache,self.logical,self.physical,self.calls=cache,logical,physical,0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:raise ValueError('unexpected/repeated physical cache update')
        self.calls+=1
        return self.cache.update(key,value,self.logical,cache_kwargs)


class CachedDecoder(training.RecurrentDecoder):
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,num_passes=None,**kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):raise ValueError('eval/FP32/no AMP/recomputation required')
        if num_passes not in (None,3):raise ValueError('formal evaluation is fixed T3')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states') or 'whisper_memory' in kwargs:
            raise ValueError('use explicit probes; no Whisper intermediate memory')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('specify exactly one input representation')
        if inputs_embeds is None:inputs_embeds=self.embed_tokens(input_ids)
        if inputs_embeds.dtype!=torch.float32 or inputs_embeds.shape[0]!=1:raise ValueError('FP32 batch1 required')
        if not (self.config.use_cache if use_cache is None else use_cache):raise ValueError('use original training decoder for no-cache reference')
        if past_key_values is None:past_key_values=DynamicCache()
        if not isinstance(past_key_values,DynamicCache):raise ValueError('native DynamicCache required')
        seen=past_key_values.get_seq_length()
        if len(past_key_values)>56 or any(past_key_values.get_seq_length(i)!=seen for i in range(56)):
            raise ValueError('all56 logical cache slots must have equal lengths')
        expected=torch.arange(seen,seen+inputs_embeds.shape[1],device=inputs_embeds.device)
        if cache_position is None:cache_position=expected
        if not torch.equal(cache_position,expected):raise ValueError('noncontiguous native cache positions')
        if position_ids is None:position_ids=cache_position.unsqueeze(0)
        mask=create_causal_mask(config=self.config,input_embeds=inputs_embeds,attention_mask=attention_mask,
            cache_position=cache_position,past_key_values=past_key_values,position_ids=position_ids)
        rope=self.rotary_emb(inputs_embeds,position_ids)
        trace,entries,mixers,loras=[],[],[],[]

        def block(x,i,*,active=False,pi=None,ri=None):
            slot=CacheSlot(past_key_values,len(trace),i)
            with lora_context(self.layers[i],active=active,p_idx=pi,rem_idx=ri):
                x=self.layers[i](x,attention_mask=mask,position_ids=position_ids,past_key_value=slot,
                    cache_position=cache_position,position_embeddings=rope,**kwargs)
            if slot.calls!=1:raise ValueError('logical KV slot did not update once')
            trace.append(i)
            return x

        anchor=inputs_embeds
        for i in range(13):anchor=block(anchor,i)
        previous=anchor
        for i in range(13,25):
            previous=block(previous,i)
            loras.append((1,i,False,None,None))
        for p in (1,2):
            pi,ri=p-1,2-p
            hidden=self.adapters.workspace_entry(anchor,previous,pi,ri)
            entries.append((p+1,pi,ri))
            for j,i in enumerate(range(13,25)):
                # Entire current sequence, using previous pass FINAL L25 state.
                hidden=self.adapters.mixers[j](hidden,previous,pi,ri)
                mixers.append((p+1,i,pi,ri))
                hidden=block(hidden,i,active=True,pi=pi,ri=ri)
                loras.append((p+1,i,True,pi,ri))
            previous=hidden
        for i in range(25,32):
            hidden=block(hidden,i,active=True)
            loras.append(('coda',i,True,None,None))
        hidden=self.norm(hidden)
        self.last_layer_trace,self.last_entry_trace=tuple(trace),tuple(entries)
        self.last_mixer_trace,self.last_lora_trace=tuple(mixers),tuple(loras)
        self.last_final_norm_calls=1
        self.last_cache_trace=tuple(range(len(trace)))
        self.last_cache_lengths=tuple(past_key_values.get_seq_length(i) for i in range(56))
        if self.last_cache_lengths!=(seen+inputs_embeds.shape[1],)*56:raise ValueError('logical KV length differs')
        self.verify_execution(trace,[],[1])
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=past_key_values)

    def verify_execution(self,trace,gates,norms):
        expected_lora=tuple((1,i,False,None,None) for i in range(13,25))
        expected_lora+=tuple((p+1,i,True,p-1,2-p) for p in (1,2) for i in range(13,25))
        expected_lora+=tuple(('coda',i,True,None,None) for i in range(25,32))
        expected_mix=tuple((p+1,i,p-1,2-p) for p in (1,2) for i in range(13,25))
        if (tuple(trace)!=SCHEDULE or self.last_layer_trace!=SCHEDULE or gates or len(norms)!=1
                or self.last_entry_trace!=((2,0,1),(3,1,0)) or self.last_mixer_trace!=expected_mix
                or self.last_lora_trace!=expected_lora or self.last_cache_trace!=tuple(range(56))
                or any(m._context!=(False,None,None) for m in self.modules() if isinstance(m,LoRALinear))):
            raise ValueError('LoopQwen56/entry2/mixer24/LoRA context/one norm execution differs')


def enable(lm):
    decoder=lm.model
    if type(decoder) is not training.RecurrentDecoder or len(decoder.layers)!=32:
        raise ValueError('requires original trained LoopQwen32 decoder')
    before={n:id(p) for n,p in decoder.named_parameters()}
    decoder.__class__=CachedDecoder
    if before!={n:id(p) for n,p in decoder.named_parameters()}:raise ValueError('Parameter identity changed')
    lm.config.use_cache=True;lm.generation_config.use_cache=True
    return decoder
