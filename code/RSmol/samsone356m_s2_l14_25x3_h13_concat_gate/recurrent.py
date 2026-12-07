"""Native Llama mask/RoPE/blocks with three shared L14-25 passes gated against the fixed L13 output.

The ordinary modules are adopted AFTER the full Samsone strict load. No
post_init, duplicated physical layers, global monkey-patch or new base weights.
The mask/position setup follows Transformers 4.54.1 LlamaModel.forward.
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel, create_causal_mask

from .contract import CORE_START, CORE_END, SCHEDULE


class SharedChannelGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(2 * width, width, dtype=torch.float32, device="cpu")
            nn.init.zeros_(self.linear.weight)
            nn.init.constant_(self.linear.bias, -2.)

    def forward(self, candidate, anchor):
        if candidate.shape != anchor.shape or candidate.ndim != 3:
            raise ValueError("gate requires matching [batch, sequence, hidden] states")
        gate = torch.sigmoid(self.linear(torch.cat((candidate, anchor), dim=-1)))
        return gate * candidate + (1. - gate) * anchor


class RecurrentDecoder(LlamaModel):
    def __init__(self, native):
        if transformers_version != "4.54.1":
            raise RuntimeError("this isolated native Llama adapter requires transformers==4.54.1")
        if len(native.layers) != 32 or native.config.num_hidden_layers != 32:
            raise ValueError("full native 32-layer LM required")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.shared_gate = SharedChannelGate(self.config.hidden_size).to(self.embed_tokens.weight.device)
        self.last_layer_trace, self.last_gate_trace = (), ()
        self.last_final_norm_calls = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, cache_position=None,
                use_cache=None, **kwargs):
        if self.gradient_checkpointing or use_cache or self.config.use_cache or past_key_values is not None:
            raise ValueError("recurrent training requires no cache and no gradient checkpointing")
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise ValueError("use explicit recurrence probes rather than HF hidden-state collection")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.dtype != torch.float32:
            raise ValueError("recurrent residual and gate must remain FP32")
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position,
            past_key_values=None, position_ids=position_ids)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds
        trace, gates = [], []
        anchor = None
        for physical in SCHEDULE:
            if physical == CORE_START and anchor is None:
                # Keep the FIRST entry (L13 output) in the graph for all passes.
                anchor = hidden
            hidden = self.layers[physical](hidden, attention_mask=causal_mask,
                position_ids=position_ids, past_key_value=None, cache_position=cache_position,
                position_embeddings=position_embeddings, **kwargs)
            trace.append(physical)
            if physical == CORE_END - 1:
                hidden = self.shared_gate(hidden, anchor)
                gates.append(len(gates) + 1)
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_gate_trace = tuple(trace), tuple(gates)
        self.last_final_norm_calls = 1
        if self.last_layer_trace != SCHEDULE or self.last_gate_trace != (1, 2, 3):
            raise RuntimeError("recurrent execution trace differs")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm):
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError("refusing to reinstall/reset an existing trained gate")
    original = lm.model.state_dict()
    parameters = dict(lm.model.named_parameters())
    recurrent = RecurrentDecoder(lm.model)
    current = recurrent.state_dict()
    if set(current) - set(original) != {"shared_gate.linear.weight", "shared_gate.linear.bias"}:
        raise ValueError("unexpected adapter state inventory")
    if any(not torch.equal(current[name], value) for name, value in original.items()):
        raise ValueError("original text weights changed during recurrence installation")
    if any(dict(recurrent.named_parameters())[name] is not value for name, value in parameters.items()):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(recurrent)
    return recurrent
