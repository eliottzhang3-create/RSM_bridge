"""LoopQwen recurrence over original, shared Qwen3 blocks (HF 4.57.6)."""
from __future__ import annotations
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3PreTrainedModel, create_causal_mask
from .adapters import AdapterConfig, LoopAdapters, LoRALinear, LORA_TARGETS, lora_context
from .contract import CORE_START, CORE_END, PASSES, PHYSICAL_LAYERS, SCHEDULE


def state_summary(x):
    with torch.no_grad():
        rms = x.detach().float().square().mean(-1).sqrt()
        return dict(rms_mean=float(rms.mean()),rms_max=float(rms.max()))


class RecurrentDecoder(Qwen3Model):
    def __init__(self,native,cfg):
        if transformers_version != '4.57.6':
            raise RuntimeError('Eureka training requires transformers==4.57.6')
        if len(native.layers) != PHYSICAL_LAYERS or native.config.num_hidden_layers != PHYSICAL_LAYERS:
            raise ValueError('complete published 28-layer Qwen3 required')
        if any(x != 'full_attention' for x in native.config.layer_types):
            raise ValueError('Eureka expects full attention, without hybrid macro-block alignment')
        Qwen3PreTrainedModel.__init__(self,native.config)
        self.padding_idx,self.vocab_size = native.padding_idx,native.vocab_size
        self.embed_tokens,self.layers = native.embed_tokens,native.layers
        self.norm,self.rotary_emb = native.norm,native.rotary_emb
        self.has_sliding_layers = False
        self.config.use_cache = False
        self.gradient_checkpointing = False
        self.adapter_config = cfg
        self.adapters = LoopAdapters(self.config.hidden_size,cfg).to(self.embed_tokens.weight.device)
        coda_end = CORE_END+min(cfg.coda_lora_layers,PHYSICAL_LAYERS-CORE_END)
        for i in range(CORE_START,coda_end):
            for parent,name in LORA_TARGETS:
                owner = getattr(self.layers[i],parent)
                wrapper = LoRALinear(getattr(owner,name),cfg.lora_rank if i < CORE_END else cfg.coda_lora_rank,
                    cfg,conditioned=i < CORE_END)
                # Only new leaves move/cast: original Parameter objects remain untouched.
                for pname,p in wrapper.named_parameters():
                    if not pname.startswith('base.'):
                        p.data = p.data.to(device=self.embed_tokens.weight.device,dtype=torch.float32)
                setattr(owner,name,wrapper)
        self.collect_diagnostics = False
        self.last_diagnostics = {}
        self.last_layer_trace,self.last_entry_trace,self.last_mixer_trace,self.last_lora_trace = (),(),(),()
        self.last_final_norm_calls = 0

    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=False,num_passes=PASSES,**kwargs):
        if self.gradient_checkpointing or self.config.use_cache or use_cache or past_key_values is not None:
            raise ValueError('training decoder forbids KV cache and activation checkpointing')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('explicit recurrence probes required instead of HF hidden-state collection')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('specify one input representation')
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if type(num_passes) is not int or not 1 <= num_passes <= self.adapter_config.t_max:
            raise ValueError('only depths T1..T3 are supported')
        if attention_mask is None or attention_mask.ndim != 2 or attention_mask.shape != inputs_embeds.shape[:2]:
            raise ValueError('an explicit 2D native padding mask is required')
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1],device=inputs_embeds.device)
        if position_ids is None:
            position_ids = attention_mask.long().cumsum(-1)-1
            position_ids = position_ids.masked_fill(attention_mask == 0,0)
        mask = create_causal_mask(config=self.config,input_embeds=inputs_embeds,
            attention_mask=attention_mask,cache_position=cache_position,past_key_values=None,position_ids=position_ids)
        pos = self.rotary_emb(inputs_embeds,position_ids)
        args = dict(attention_mask=mask,position_ids=position_ids,past_key_values=None,
                    cache_position=cache_position,position_embeddings=pos,use_cache=False)
        trace,entries,mixers,loras,diagnostics = [],[],[],[],{}
        with torch.no_grad():
            anchor = inputs_embeds
            for i in range(CORE_START):
                anchor = self.layers[i](anchor,**args)
                trace.append(i)
            previous = anchor
            for i in range(CORE_START,CORE_END):
                with lora_context(self.layers[i],active=False):
                    previous = self.layers[i](previous,**args)
                trace.append(i)
                loras.append((1,i,False,None,None))
        anchor,previous = anchor.detach(),previous.detach()
        if self.collect_diagnostics:
            diagnostics.update(anchor=state_summary(anchor),pass1=state_summary(previous))
        for p in range(1,num_passes):
            pi,ri = p-1,num_passes-1-p
            hidden = self.adapters.workspace_entry(anchor,previous,pi,ri)
            entries.append((p+1,pi,ri))
            for j,i in enumerate(range(CORE_START,CORE_END)):
                hidden = self.adapters.mixers[j](hidden,previous,pi,ri)
                mixers.append((p+1,i,pi,ri))
                with lora_context(self.layers[i],active=True,p_idx=pi,rem_idx=ri):
                    hidden = self.layers[i](hidden,**args)
                trace.append(i)
                loras.append((p+1,i,True,pi,ri))
            previous = hidden  # M2 deliberately remains attached.
            if self.collect_diagnostics:
                entry = self.adapters.workspace_entry
                gs = torch.tanh(entry.effective('g_state',pi,ri)).detach()
                gm = entry.effective('g_mix',pi,ri).detach()
                diagnostics[f'pass{p+1}'] = {**state_summary(hidden),'state_gate_abs_max':float(gs.abs().max()),
                    'mix_gate_abs_max':float(gm.abs().max()),
                    'mixer_gamma_abs_max':max(float(m.effective(pi,ri)[0].detach().abs().max()) for m in self.adapters.mixers),
                    'mixer_dkappa_abs_max':max(float(m.effective(pi,ri)[1].detach().abs().max()) for m in self.adapters.mixers)}
        hidden = previous
        for i in range(CORE_END,PHYSICAL_LAYERS):
            with lora_context(self.layers[i],active=num_passes > 1):
                hidden = self.layers[i](hidden,**args)
            trace.append(i)
            loras.append(('coda',i,num_passes > 1,None,None))
        hidden = self.norm(hidden)
        expected = tuple(range(CORE_START))+tuple(range(CORE_START,CORE_END))*num_passes+tuple(range(CORE_END,PHYSICAL_LAYERS))
        if tuple(trace) != expected or (num_passes == PASSES and expected != SCHEDULE):
            raise RuntimeError('logical block schedule differs')
        self.last_layer_trace,self.last_entry_trace = tuple(trace),tuple(entries)
        self.last_mixer_trace,self.last_lora_trace = tuple(mixers),tuple(loras)
        self.last_final_norm_calls,self.last_diagnostics = 1,diagnostics
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=None)


def install(lm,cfg=AdapterConfig()):
    if isinstance(lm.model,RecurrentDecoder):
        raise ValueError('refusing to reset installed adapters')
    ids = {id(p) for p in lm.model.parameters()}
    recurrent = RecurrentDecoder(lm.model,cfg)
    if not ids.issubset({id(p) for p in recurrent.parameters()}):
        raise ValueError('original Parameter objects replaced')
    lm.model = recurrent
    return recurrent
