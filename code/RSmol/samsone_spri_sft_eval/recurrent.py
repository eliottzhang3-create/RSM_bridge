"""Shared native blocks, pass-specific norms/gates, full logical-slot KV caches."""
from __future__ import annotations

import copy
import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel

from .registry import LOOP_TRACE as TRACE


class LoopAdapter(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.attn_norm = copy.deepcopy(layer.input_layernorm)
        self.moe_norm = copy.deepcopy(layer.post_attention_layernorm)
        width = layer.self_attn.q_proj.in_features
        self.attn_gate = nn.Linear(width, 1, dtype=torch.float32)
        self.moe_gate = nn.Linear(width, 1, dtype=torch.float32)
        for gate in (self.attn_gate, self.moe_gate):
            nn.init.zeros_(gate.weight); nn.init.constant_(gate.bias, -3.)


class LogicalSlot:
    """Translate a fixed physical Attention.layer_idx without mutating that layer."""
    def __init__(self, cache, physical, logical):
        self.cache, self.physical, self.logical, self.calls = cache, physical, logical, 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError('wrong or repeated logical KV update')
        self.calls += 1
        return self.cache.update(key, value, self.logical, cache_kwargs)


def causal_mask(valid, past, query, dtype):
    width = valid.shape[1]
    keys = torch.arange(width, device=valid.device)
    positions = torch.arange(past, past+query, device=valid.device)
    qvalid = valid[:, past:]
    allow = (keys[None,None,:] <= positions[None,:,None]) & valid[:,None,:] & qvalid[:,:,None]
    # Each padded query gets a harmless self key; valid queries never see padding.
    allow |= (~qvalid)[:,:,None] & (keys[None,None,:] == positions[None,:,None])
    return torch.zeros((len(valid),1,query,width), device=valid.device, dtype=dtype).masked_fill(~allow[:,None], float('-inf'))


def gate_statistics(gate, output, residual, valid):
    g = gate.detach()[valid].double().flatten()
    update = (gate.detach()*output.detach())[valid].double()
    r = residual.detach()[valid].double()
    if not len(g):
        return gate.new_tensor([0.,0.,0.,0.,0.,0.,0.,0.,0.], dtype=torch.float64)
    return torch.stack((g.sum(), g.square().sum(), g.min(), g.max(), (g<.01).sum(), (g>.99).sum(),
                        update.square().sum(), r.square().sum(), g.new_tensor(len(g)))).double()


class RecurrentDecoder(LlamaModel):
    def __init__(self, native):
        if len(native.layers) != 30:
            raise ValueError('native30 required')
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers, self.norm = native.embed_tokens, native.layers, native.norm
        self.rotary_emb = native.rotary_emb
        self.gradient_checkpointing = False
        self.loop_adapters = nn.ModuleList([LoopAdapter(x) for x in self.layers[5:25]])
        self.loop_step_emb = nn.Parameter(torch.zeros(native.config.hidden_size, dtype=torch.float32))
        self.gate_override = None
        self.collect_diagnostics, self.real = False, True
        self.records, self.last_trace, self.gate_records = [], [], []

    def clear_records(self):
        self.records.clear(); self.gate_records.clear()
        for layer in self.layers[5:25]:
            layer.mlp.last = layer.mlp.valid_mask = None
            layer.mlp.collect_diagnostics = False

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, **kwargs):
        unsupported = {k:v for k,v in kwargs.items() if k not in ('return_dict','output_attentions','output_hidden_states') or v not in (None,False,True) or (k != 'return_dict' and v)}
        if unsupported or self.gradient_checkpointing:
            raise ValueError('unsupported recurrent forward/recomputation options: '+','.join(unsupported))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        b,q,_ = x.shape
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if self.training and (use_cache or past_key_values is not None):
            raise ValueError('training uses full sequence and no cross-forward cache')
        if past_key_values is not None and (not use_cache or not isinstance(past_key_values, DynamicCache)):
            raise ValueError('only full logical50 DynamicCache is supported')
        cache = (past_key_values if past_key_values is not None else DynamicCache()) if use_cache else None
        past = cache.get_seq_length() if cache is not None else 0
        if cache is not None and past and (len(cache) != 50 or any(cache.get_seq_length(i) != past for i in range(50))):
            raise ValueError('all50 independent KV slots must have equal historical length')
        if attention_mask is None or tuple(attention_mask.shape) != (b,past+q) or q <= 0:
            raise ValueError('complete effective attention mask required')
        if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
            raise ValueError('binary attention mask required')
        valid = attention_mask.bool(); qvalid = valid[:,past:]
        positions = torch.arange(past,past+q,device=x.device)
        if cache_position is not None and not torch.equal(cache_position,positions):
            raise ValueError('original sequence cache positions required for both passes')
        expected = (attention_mask.long().cumsum(-1)-1).clamp_min(0)[:,past:]
        if position_ids is None:
            position_ids = expected
        if position_ids.shape[0] == 1 and b > 1:
            position_ids = position_ids.expand(b,-1)
        if not torch.equal(position_ids,expected) or int(expected.max()) >= self.config.max_position_embeddings:
            raise ValueError('real-token RoPE positions/context differ')
        mask = causal_mask(valid,past,q,x.dtype)
        rope = self.rotary_emb(x,position_ids)
        self.clear_records(); self.last_trace = []
        effective = qvalid if self.real else torch.zeros_like(qvalid)
        pad = qvalid[:,:,None].to(x.dtype)
        try:
            for logical,physical in enumerate(TRACE):
                if logical == 25 and self.gate_override != 0.:
                    x = (x+self.loop_step_emb)*pad
                layer = self.layers[physical]
                slot = LogicalSlot(cache,physical,logical) if cache is not None else None
                kw = dict(attention_mask=mask,position_ids=position_ids,past_key_value=slot,
                          use_cache=bool(use_cache),cache_position=positions,position_embeddings=rope)
                moe = layer.mlp if 5 <= physical < 25 else None
                if moe is not None:
                    moe.valid_mask = effective
                    moe.collect_diagnostics = self.collect_diagnostics
                if 25 <= logical < 45:
                    adapter = self.loop_adapters[physical-5]
                    h = adapter.attn_norm(x)
                    a,_ = layer.self_attn(hidden_states=h,**kw)
                    ga = torch.sigmoid(adapter.attn_gate(h))
                    if self.gate_override is not None:
                        ga = ga*0.+self.gate_override
                    if self.collect_diagnostics:
                        astat = gate_statistics(ga,a,x,effective)
                    x = (x+ga*a)*pad
                    h = adapter.moe_norm(x); m = moe(h)
                    gm = torch.sigmoid(adapter.moe_gate(h))
                    if self.gate_override is not None:
                        gm = gm*0.+self.gate_override
                    if self.collect_diagnostics:
                        self.gate_records.append(torch.stack((astat,gate_statistics(gm,m,x,effective))))
                    x = (x+gm*m)*pad
                else:
                    x = layer(x,**kw)*pad
                self.last_trace.append(physical)
                if slot is not None and slot.calls != 1:
                    raise ValueError('missing logical KV update')
                if moe is not None:
                    self.records.append(moe.last); moe.last = None
            if cache is not None and (len(cache) != 50 or any(cache.get_seq_length(i) != past+q for i in range(50))):
                raise ValueError('wrong full logical50 KV lengths')
            return BaseModelOutputWithPast(last_hidden_state=self.norm(x)*pad,past_key_values=cache)
        except BaseException:
            self.clear_records()
            raise
        finally:
            for layer in self.layers[5:25]:
                layer.mlp.valid_mask = None


def install(audio_lm):
    lm = audio_lm.text_model.model
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError('loop decoder already installed')
    lm.model = RecurrentDecoder(lm.model)
    return lm.model
