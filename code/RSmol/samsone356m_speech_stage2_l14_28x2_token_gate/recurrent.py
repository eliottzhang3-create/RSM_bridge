"""Native32 modules shared across L14..28 twice, current-output scalar gate."""
from __future__ import annotations

import torch
from torch import nn
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel, create_causal_mask
from .contract import CORE_START, CORE_END, PASSES, SCHEDULE


class SharedTokenGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(width, 1, dtype=torch.float32, device="cpu")
            nn.init.zeros_(self.linear.weight)
            nn.init.constant_(self.linear.bias, -2.)

    def values(self, candidate):
        return torch.sigmoid(self.linear(candidate))

    def forward(self, candidate, previous):
        if candidate.shape != previous.shape or candidate.ndim != 3:
            raise ValueError("token gate needs matching B,T,H states")
        gate = self.values(candidate)
        return gate * candidate + (1. - gate) * previous


class RecurrentDecoder(LlamaModel):
    def __init__(self, native):
        if transformers_version != "4.54.1":
            raise RuntimeError("native recurrence requires transformers==4.54.1")
        if type(native) is not LlamaModel or len(native.layers) != 32 or native.config.num_hidden_layers != 32:
            raise ValueError("expected unadapted native32 Llama before recurrence install")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.shared_gate = SharedTokenGate(self.config.hidden_size).to(self.embed_tokens.weight.device)
        self.last_layer_trace, self.last_gate_trace = (), ()
        self.last_final_norm_calls, self.last_gate_stats = 0, None

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, cache_position=None, use_cache=None, **kwargs):
        self.last_gate_stats = None
        if use_cache or self.config.use_cache or past_key_values is not None or self.gradient_checkpointing:
            raise ValueError("token-gate recurrence requires full prefixes, no KV cache/checkpointing")
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise ValueError("use explicit recurrence probes")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one input representation")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if x.dtype != torch.float32:
            raise ValueError("token-gate recurrence requires FP32")
        if (attention_mask is None or attention_mask.shape != x.shape[:2]
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())
                or not bool(attention_mask.bool().any(-1).all())):
            raise ValueError("explicit nonempty binary mask required")
        positions = torch.arange(x.shape[1], device=x.device)
        if cache_position is None: cache_position = positions
        if not torch.equal(cache_position, positions):
            raise ValueError("no-cache full-prefix positions must be contiguous")
        if position_ids is None: position_ids = positions.unsqueeze(0)
        causal = create_causal_mask(config=self.config, input_embeds=x, attention_mask=attention_mask,
            cache_position=cache_position, past_key_values=None, position_ids=position_ids)
        rope = self.rotary_emb(x, position_ids)
        hidden, previous = x, None
        trace, calls, stats = [], [], []
        valid = attention_mask.bool()
        try:
            for physical in SCHEDULE:
                if physical == CORE_START: previous = hidden
                hidden = self.layers[physical](hidden, attention_mask=causal, position_ids=position_ids,
                    past_key_value=None, cache_position=cache_position, position_embeddings=rope, **kwargs)
                trace.append(physical)
                if physical == CORE_END - 1:
                    candidate = hidden
                    hidden = self.shared_gate(candidate, previous)
                    with torch.no_grad():
                        values = self.shared_gate.values(candidate.detach()).squeeze(-1)[valid].double()
                        stats.append(torch.stack([values.sum(), values.square().sum(), values.new_tensor(values.numel()),
                            values.min(), values.max(), (values < .05).sum(), (values > .95).sum()]))
                    calls.append(len(calls) + 1)
                    previous = None
            hidden = self.norm(hidden)
            self.last_layer_trace, self.last_gate_trace = tuple(trace), tuple(calls)
            self.last_final_norm_calls = 1
            if self.last_layer_trace != SCHEDULE or self.last_gate_trace != tuple(range(1, PASSES + 1)):
                raise ValueError("token-gate 47-call/two-fusion trajectory differs")
            self.last_gate_stats = torch.stack(stats)
            return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)
        except BaseException:
            self.last_gate_stats = None
            raise


def install(lm):
    if type(lm.model) is not LlamaModel:
        raise ValueError("refusing to reinstall/reset an adapted decoder")
    original, parameters = dict(lm.model.state_dict()), dict(lm.model.named_parameters())
    recurrent = RecurrentDecoder(lm.model)
    state, current = recurrent.state_dict(), dict(recurrent.named_parameters())
    if set(state) - set(original) != {"shared_gate.linear.weight", "shared_gate.linear.bias"} or not set(original).issubset(state):
        raise ValueError("unexpected recurrence state inventory")
    if any(not torch.equal(state[name], value) for name, value in original.items()):
        raise ValueError("inherited state changed during recurrence install")
    if any(current[name] is not parameter for name, parameter in parameters.items()):
        raise ValueError("inherited Parameter object changed")
    lm.set_decoder(recurrent)
    return recurrent
