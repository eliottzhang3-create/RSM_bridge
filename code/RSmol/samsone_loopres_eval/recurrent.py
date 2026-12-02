"""Inference-only KV slots; original LoopRes layers/read/parameters are reused."""
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from samsone_s2_l11_22x3_loopres import recurrent as training
from . import registry


class CacheSlot:
    def __init__(self,cache,logical,physical):
        self.cache,self.logical,self.physical=cache,logical,physical
        self.calls=0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:
            raise ValueError('unexpected or repeated physical attention cache update')
        self.calls+=1
        return self.cache.update(key,value,self.logical,cache_kwargs)


class CachedLoopResForward:
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,**kwargs):
        if self.training or self.gradient_checkpointing or torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('LoopRes inference requires eval/FP32/no AMP/no recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit LoopRes probes rather than HF state collection')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('specify exactly one input representation')
        if inputs_embeds is None:inputs_embeds=self.embed_tokens(input_ids)
        if inputs_embeds.dtype!=torch.float32:raise ValueError('LoopRes reads and residuals must remain FP32')
        use_cache=self.config.use_cache if use_cache is None else use_cache
        if not use_cache and past_key_values is not None:raise ValueError('no-cache reference received stale cache')
        if use_cache:
            if past_key_values is None:past_key_values=DynamicCache()
            if not isinstance(past_key_values,DynamicCache):raise ValueError('only native DynamicCache is supported')
            seen=past_key_values.get_seq_length()
            if len(past_key_values) not in (0,54) or any(past_key_values.get_seq_length(i)!=seen for i in range(54)):
                raise ValueError('all 54 logical KV slots must have equal sequence lengths')
        else:seen=0
        expected_positions=torch.arange(seen,seen+inputs_embeds.shape[1],device=inputs_embeds.device)
        if cache_position is None:cache_position=expected_positions
        if not torch.equal(cache_position,expected_positions):raise ValueError('noncontiguous native cache positions')
        if position_ids is None:position_ids=cache_position.unsqueeze(0)
        causal_mask=create_causal_mask(config=self.config,input_embeds=inputs_embeds,attention_mask=attention_mask,
            cache_position=cache_position,past_key_values=past_key_values,position_ids=position_ids)
        attention=dict(attention_mask=causal_mask,position_ids=position_ids,cache_position=cache_position,
            position_embeddings=self.rotary_emb(inputs_embeds,position_ids),**kwargs)
        trace,blocks_trace,reads,slots=[],[],[],[]

        def execute(physical,hidden,**loop):
            logical=len(trace)
            slot=CacheSlot(past_key_values,logical,physical) if use_cache else None
            value=self.layers[physical](hidden,past_key_value=slot,**attention,**loop)
            if slot is not None:
                if slot.calls!=1:raise ValueError('attention did not update its logical KV slot exactly once')
                slots.append(logical)
            trace.append(physical)
            return value

        # The read/source/partial-sum execution is the original training
        # recurrence. Reads are token-local; no source hidden state persists
        # between generation forwards. Only attention KV persists.
        prelude=inputs_embeds
        for physical in range(10):prelude=execute(physical,prelude)
        window=[(prelude,self.loopres.prelude_key,'P')]
        for step in range(3):
            blocks=[]
            for block in range(2):
                partial=None
                sources=(*window,*blocks)
                for physical in range(10+block*6,16+block*6):
                    partial=execute(physical,partial,sources=sources,step=step,
                        update_key=self.loopres.update_keys[step][block],reader=self.loopres.reader,read_trace=reads)
                blocks.append((partial,self.loopres.block_keys[step][block],f'B{step+1}.{block+1}'))
                blocks_trace.append((step+1,block+1,len(trace)))
            if step+1<3:
                window+=blocks
                if step>=1:del window[1:3]
        sources=(*window,*blocks)
        reads.append((3,-1,'readout',tuple(p[2] for p in sources)))
        hidden=self.loopres.reader(sources,self.loopres.output_query,self.loopres.output_content_query,self.loopres.output_norm)
        for physical in range(22,30):hidden=execute(physical,hidden)
        hidden=self.norm(hidden)
        self.last_layer_trace,self.last_block_trace,self.last_read_trace=tuple(trace),tuple(blocks_trace),tuple(reads)
        self.last_final_norm_calls=1
        self.last_cache_trace=tuple(slots)
        self.last_cache_lengths=tuple(past_key_values.get_seq_length(i) for i in range(54)) if use_cache else ()
        if (self.last_layer_trace!=registry.SCHEDULE or self.last_block_trace!=registry.BLOCK_TRACE
                or self.last_read_trace!=registry.READ_TRACE):
            raise ValueError('LoopRes layer/block/source/readout execution differs from the registered architecture')
        if use_cache and self.last_cache_lengths!=(seen+inputs_embeds.shape[1],)*54:
            raise ValueError('LoopRes logical KV lengths grew incorrectly')
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=past_key_values)


class CachedLoopResDecoder(CachedLoopResForward,training.RecurrentDecoder):
    pass


def enable(lm,model=registry.MODEL):
    decoder=lm.model
    if model!=registry.MODEL or type(decoder) is not training.RecurrentDecoder or training.SCHEDULE!=registry.SCHEDULE:
        raise ValueError('cache adaptation requires the corresponding freshly installed LoopRes training decoder')
    if (len(decoder.layers)!=30 or any('shared_gate' in n for n in decoder.state_dict())
            or any(layer.self_attn.layer_idx!=i for i,layer in enumerate(decoder.layers))
            or sum(p.numel() for n,p in decoder.named_parameters() if training.is_adapter_name(n))
                !=training.adapter_parameter_count(lm.config.hidden_size)):
        raise ValueError('LoopRes module/adapter/physical-layer inventory differs')
    before={n:id(p) for n,p in decoder.named_parameters()}
    decoder.__class__=CachedLoopResDecoder
    if before!={n:id(p) for n,p in decoder.named_parameters()}:raise ValueError('cache adaptation replaced Parameters')
    lm.config.use_cache=True
    lm.generation_config.use_cache=True
    return decoder
