"""Inference-only 60/54-slot cache around the trained recurrent decoders.

Physical layer_idx values and every original Parameter remain untouched. A
per-call cache view remaps only attention.update to the logical execution slot.
"""
import importlib
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from . import registry


class CacheSlot:
    def __init__(self,cache,logical,physical):
        self.cache,self.logical,self.physical=cache,logical,physical
        self.calls=0

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if layer_idx!=self.physical or self.calls:raise ValueError('unexpected/repeated physical attention cache update')
        self.calls+=1
        return self.cache.update(key,value,self.logical,cache_kwargs)


class CachedRecurrentForward:
    # Reuse the installed/trained instance; no constructor, gate reset or post_init.
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,**kwargs):
        if self.training or self.gradient_checkpointing or torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('cached recurrent evaluation requires eval/FP32/no AMP/no recomputation')
        spec=registry.MODELS[self._ac_avqa_eval_model]
        schedule=spec['schedule'];start,end=spec['core'][0],spec['core'][-1]
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit layer/gate probes')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('specify exactly one input representation')
        if inputs_embeds is None:inputs_embeds=self.embed_tokens(input_ids)
        if inputs_embeds.dtype!=torch.float32:raise ValueError('recurrent inference must remain FP32')
        use_cache=self.config.use_cache if use_cache is None else use_cache
        if not use_cache and past_key_values is not None:raise ValueError('no-cache reference must not receive stale cache')
        if use_cache:
            if past_key_values is None:past_key_values=DynamicCache()
            if not isinstance(past_key_values,DynamicCache):raise ValueError('only native dynamic cache is supported')
            seen=past_key_values.get_seq_length()
            if len(past_key_values)>len(schedule) or any(past_key_values.get_seq_length(i)!=seen for i in range(len(schedule))):
                raise ValueError('all logical cache slots must have equal sequence lengths')
        else:seen=0
        if cache_position is None:cache_position=torch.arange(seen,seen+inputs_embeds.shape[1],device=inputs_embeds.device)
        if not torch.equal(cache_position,torch.arange(seen,seen+inputs_embeds.shape[1],device=inputs_embeds.device)):
            raise ValueError('native contiguous cache positions differ')
        if position_ids is None:position_ids=cache_position.unsqueeze(0)
        causal_mask=create_causal_mask(config=self.config,input_embeds=inputs_embeds,attention_mask=attention_mask,
            cache_position=cache_position,past_key_values=past_key_values,position_ids=position_ids)
        position_embeddings=self.rotary_emb(inputs_embeds,position_ids)
        hidden=inputs_embeds;trace=[];gates=[];previous=None;slots=[]
        for logical,physical in enumerate(schedule):
            if physical==start:previous=hidden
            slot=CacheSlot(past_key_values,logical,physical) if use_cache else None
            hidden=self.layers[physical](hidden,attention_mask=causal_mask,position_ids=position_ids,
                past_key_value=slot,cache_position=cache_position,position_embeddings=position_embeddings,**kwargs)
            if slot is not None:
                if slot.calls!=1:raise ValueError('logical cache slot not updated exactly once')
                slots.append(logical)
            trace.append(physical)
            if physical==end:
                hidden=self.shared_gate(hidden,previous);gates.append(len(gates)+1);previous=None
        hidden=self.norm(hidden)
        self.last_layer_trace,self.last_gate_trace=tuple(trace),tuple(gates)
        self.last_final_norm_calls=1
        self.last_cache_trace=tuple(slots)
        self.last_cache_lengths=tuple(past_key_values.get_seq_length(i) for i in range(len(schedule))) if use_cache else ()
        if self.last_layer_trace!=schedule or self.last_gate_trace!=(1,2,3):
            raise ValueError('registered-range execution/gate trace differs from the selected model')
        if use_cache and self.last_cache_lengths!=(seen+inputs_embeds.shape[1],)*len(schedule):
            raise ValueError('recurrent logical cache length grew incorrectly')
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=past_key_values)


_CLASSES={}


def enable(lm,model):
    spec=registry.MODELS[model]
    if model=='full':raise ValueError('single-pass model uses the original native decoder/cache')
    training=importlib.import_module(spec['package']+'.recurrent')
    contract=importlib.import_module(spec['package']+'.contract')
    decoder=lm.model
    if type(decoder) is not training.RecurrentDecoder or contract.SCHEDULE!=spec['schedule']:
        raise ValueError('cache adaptation requires the corresponding freshly installed range training decoder')
    if len(decoder.layers)!=30 or len(spec['schedule'])!=30+2*len(spec['core']):
        raise ValueError('expected thirty physical layers and three registered core passes')
    before={n:id(p) for n,p in decoder.named_parameters()}
    if model not in _CLASSES:
        _CLASSES[model]=type('Cached_'+model,(CachedRecurrentForward,training.RecurrentDecoder),{'__module__':__name__})
    decoder.__class__=_CLASSES[model]
    decoder._ac_avqa_eval_model=model
    if before!={n:id(p) for n,p in decoder.named_parameters()}:raise ValueError('cache adaptation replaced model Parameters')
    lm.config.use_cache=True
    lm.generation_config.use_cache=True
    return decoder
