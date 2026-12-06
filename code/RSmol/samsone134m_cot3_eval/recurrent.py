"""Answer-only four-loop75-slot cache; no auxiliary exits or step-tail LoRA."""
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from samsone_cot3_l11_25x4_lora import recurrent as training
from samsone_cot3_l11_25x4_lora.contract import SCHEDULE


class CacheSlot:
    def __init__(self,cache,logical,physical):
        self.cache,self.logical,self.physical,self.calls=cache,logical,physical,0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:raise ValueError('unexpected/repeated physical cache update')
        self.calls+=1
        return self.cache.update(key,value,self.logical,cache_kwargs)


class CachedDecoder(training.RecurrentDecoder):
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,**kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):raise ValueError('eval/FP32/no AMP/recomputation required')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):raise ValueError('use explicit probes')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('specify exactly one input representation')
        if inputs_embeds is None:inputs_embeds=self.embed_tokens(input_ids)
        if inputs_embeds.dtype!=torch.float32 or inputs_embeds.shape[0]!=1:raise ValueError('FP32 batch1 required')
        if not (self.config.use_cache if use_cache is None else use_cache):raise ValueError('use original training decoder for no-cache reference')
        if past_key_values is None:past_key_values=DynamicCache()
        if not isinstance(past_key_values,DynamicCache):raise ValueError('native DynamicCache required')
        seen=past_key_values.get_seq_length()
        if len(past_key_values)>75 or any(past_key_values.get_seq_length(i)!=seen for i in range(75)):
            raise ValueError('all75 logical cache slots must have equal lengths')
        expected=torch.arange(seen,seen+inputs_embeds.shape[1],device=inputs_embeds.device)
        if cache_position is None:cache_position=expected
        if not torch.equal(cache_position,expected):raise ValueError('noncontiguous native cache positions')
        if position_ids is None:position_ids=cache_position.unsqueeze(0)
        mask=create_causal_mask(config=self.config,input_embeds=inputs_embeds,attention_mask=attention_mask,
            cache_position=cache_position,past_key_values=past_key_values,position_ids=position_ids)
        rope=self.rotary_emb(inputs_embeds,position_ids)
        trace,gates,banks=[],[],[]

        def block(x,i,bank=None):
            slot=CacheSlot(past_key_values,len(trace),i)
            args=dict(attention_mask=mask,position_ids=position_ids,past_key_value=slot,
                      cache_position=cache_position,position_embeddings=rope,**kwargs)
            # Reuse original differentiable effective-weight formula W+2*B@A.
            # Do not merge banks into shared base Parameters or use tail banks.
            x=self.block(i,x,args,bank)
            if slot.calls!=1:raise ValueError('logical KV slot did not update once')
            trace.append(i)
            return x

        hidden=inputs_embeds
        for i in range(10):hidden=block(hidden,i)
        for phase in range(4):
            previous=hidden
            for i in range(10,25):
                hidden=block(hidden,i,self.loop_loras[phase][i-10])
                banks.append((phase+1,i))
            hidden=self.shared_gate(hidden,previous);gates.append(phase+1)
        for i in range(25,30):hidden=block(hidden,i)
        hidden=self.norm(hidden)
        self.last_layer_trace,self.last_gate_trace=tuple(trace),tuple(gates)
        self.last_bank_trace,self.last_final_norm_calls=tuple(banks),1
        self.last_cache_trace=tuple(range(len(trace)))
        self.last_cache_lengths=tuple(past_key_values.get_seq_length(i) for i in range(75))
        if self.last_cache_lengths!=(seen+inputs_embeds.shape[1],)*75:raise ValueError('logical KV length differs')
        self.verify_execution(trace,[25,40,55,70],[1])
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=past_key_values)

    def verify_execution(self,trace,gates,norms):
        if (tuple(trace)!=SCHEDULE or self.last_layer_trace!=SCHEDULE or gates!=[25,40,55,70]
                or len(norms)!=1 or self.last_gate_trace!=(1,2,3,4) or self.last_final_norm_calls!=1
                or self.last_bank_trace!=tuple((p+1,i) for p in range(4) for i in range(10,25))
                or self.last_cache_trace!=tuple(range(75))):
            raise ValueError('CoT75/four gates/four loop banks/one answer norm execution differs')


def enable(lm):
    decoder=lm.model
    if type(decoder) is not training.RecurrentDecoder or len(decoder.layers)!=30:
        raise ValueError('requires original trained CoT30 four-loop decoder')
    before={n:id(p) for n,p in decoder.named_parameters()}
    decoder.__class__=CachedDecoder
    if before!={n:id(p) for n,p in decoder.named_parameters()}:raise ValueError('Parameter identity changed')
    lm.config.use_cache=True;lm.generation_config.use_cache=True
    return decoder
