"""Native Llama mask/RoPE/blocks with three shared L14-25 passes with two delta-RMS reentries.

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


class SharedResidualRMSNorm(nn.Module):
    """One trainable scale shared by the two residual reentry operations."""
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width, dtype=torch.float32, device="cpu"))
        self.eps = 1e-5

    def forward(self, delta):
        if delta.ndim != 3 or delta.shape[-1] != self.weight.numel():
            raise ValueError("residual RMSNorm requires [batch, sequence, hidden]")
        return self.weight * (delta * torch.rsqrt(delta.square().mean(-1, keepdim=True) + self.eps))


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
        self.reentry_norm = SharedResidualRMSNorm(self.config.hidden_size).to(self.embed_tokens.weight.device)
        self.last_layer_trace, self.last_reentry_trace = (), ()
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
            raise ValueError("recurrent residual and RMSNorm must remain FP32")
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position,
            past_key_values=None, position_ids=position_ids)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds
        trace, reentries = [], []
        pass_index = 0
        previous = None
        for physical in SCHEDULE:
            if physical == CORE_START:
                previous = hidden
            hidden = self.layers[physical](hidden, attention_mask=causal_mask,
                position_ids=position_ids, past_key_value=None, cache_position=cache_position,
                position_embeddings=position_embeddings, **kwargs)
            trace.append(physical)
            if physical == CORE_END - 1:
                pass_index += 1
                if pass_index < 3:
                    # Subtract THIS pass's entry and accumulate back onto it.
                    delta = hidden - previous
                    hidden = previous + self.reentry_norm(delta)
                    reentries.append(pass_index)
                # Pass three exits directly to L26: no gate or reentry norm.
                previous = None
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_reentry_trace = tuple(trace), tuple(reentries)
        self.last_final_norm_calls = 1
        if self.last_layer_trace != SCHEDULE or self.last_reentry_trace != (1, 2) or pass_index != 3:
            raise RuntimeError("recurrent execution trace differs")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm):
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError("refusing to reinstall/reset an existing trained residual RMSNorm")
    original = lm.model.state_dict()
    parameters = dict(lm.model.named_parameters())
    recurrent = RecurrentDecoder(lm.model)
    current = recurrent.state_dict()
    if set(current) - set(original) != {"reentry_norm.weight"}:
        raise ValueError("unexpected adapter state inventory")
    if any(not torch.equal(current[name], value) for name, value in original.items()):
        raise ValueError("original text weights changed during recurrence installation")
    if any(dict(recurrent.named_parameters())[name] is not value for name, value in parameters.items()):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(recurrent)
    return recurrent
