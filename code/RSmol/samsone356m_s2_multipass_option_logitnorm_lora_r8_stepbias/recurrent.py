"""Native Llama mask/RoPE/blocks with three shared L14-25 gated passes.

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
from .adapters import install as install_lora, bank_context, BANKS, audit as audit_adapters


class SharedChannelGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(2 * width, width, dtype=torch.float32, device="cpu")
            nn.init.zeros_(self.linear.weight)
            nn.init.constant_(self.linear.bias, -2.)

    def forward(self, candidate, previous):
        if candidate.shape != previous.shape or candidate.ndim != 3:
            raise ValueError("gate requires matching [batch, sequence, hidden] states")
        gate = torch.sigmoid(self.linear(torch.cat((candidate, previous), dim=-1)))
        return gate * candidate + (1. - gate) * previous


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
        install_lora(list(self.layers)[CORE_START:CORE_END])
        self.step_biases = nn.ParameterDict({name:nn.Parameter(torch.zeros(self.config.hidden_size, dtype=torch.float32,
            device=self.embed_tokens.weight.device)) for name in BANKS})
        self.last_adapter_trace = ()
        self.last_layer_trace, self.last_gate_trace = (), ()
        self.last_final_norm_calls = 0

    def three_exits(self, inputs_embeds, attention_mask):
        """Differentiable post-gate states, each through the full shared coda."""
        if self.config.use_cache or self.gradient_checkpointing or inputs_embeds.dtype != torch.float32:
            raise ValueError('three-exit training requires FP32/no-cache/no-checkpointing')
        positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        ids = positions[None, :]
        causal = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=positions, past_key_values=None, position_ids=ids)
        rope = self.rotary_emb(inputs_embeds, ids)
        trace, anchors = [], []
        adapter_trace = []
        def block(h, physical, branch, bank=None):
            trace.append((branch, physical))
            adapter_trace.append((physical, bank))
            if CORE_START <= physical < CORE_END:
                with bank_context(self.layers[physical], bank):
                    return self.layers[physical](h, attention_mask=causal, position_ids=ids,
                        past_key_value=None, cache_position=positions, position_embeddings=rope)
            return self.layers[physical](h, attention_mask=causal, position_ids=ids,
                past_key_value=None, cache_position=positions, position_embeddings=rope)
        h = inputs_embeds
        for i in range(13):
            h = block(h, i, 'shared')
        for t in range(3):
            bank = None if t==0 else BANKS[t-1]
            if bank is not None:
                h = h + self.step_biases[bank]
            previous = h
            for i in range(13, 25):
                h = block(h, i, 'shared', bank)
            h = self.shared_gate(h, previous)
            anchors.append(h)
        result = []
        for t, h in enumerate(anchors):
            for i in range(25, 32):
                h = block(h, i, f'T{t+1}')
            result.append(self.norm(h))
        self.last_exit_layer_trace = tuple(trace)
        self.last_adapter_trace = tuple(adapter_trace)
        audit_adapters(self)
        if len(trace) != 70:
            raise RuntimeError('three-exit graph requires70 blocks')
        return result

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
        trace, gates, adapter_trace = [], [], []
        previous = None
        bank = None
        for physical in SCHEDULE:
            if physical == CORE_START:
                bank = None if not gates else BANKS[len(gates)-1]
                if bank is not None:
                    hidden = hidden + self.step_biases[bank]
                previous = hidden
            adapter_trace.append((physical,bank if CORE_START <= physical < CORE_END else None))
            if CORE_START <= physical < CORE_END:
                with bank_context(self.layers[physical],bank):
                    hidden = self.layers[physical](hidden, attention_mask=causal_mask,
                        position_ids=position_ids, past_key_value=None, cache_position=cache_position,
                        position_embeddings=position_embeddings, **kwargs)
            else:
                hidden = self.layers[physical](hidden, attention_mask=causal_mask,
                    position_ids=position_ids, past_key_value=None, cache_position=cache_position,
                    position_embeddings=position_embeddings, **kwargs)
            trace.append(physical)
            if physical == CORE_END - 1:
                hidden = self.shared_gate(hidden, previous)
                gates.append(len(gates) + 1)
                previous = None
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_gate_trace = tuple(trace), tuple(gates)
        self.last_final_norm_calls = 1
        self.last_adapter_trace = tuple(adapter_trace)
        audit_adapters(self)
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
    extra = set(current) - set(original)
    expected = {"shared_gate.linear.weight", "shared_gate.linear.bias", 'step_biases.pass2','step_biases.pass3'}
    expected.update(f'layers.{i}.{name}.lora_banks.{bank}.{side}' for i in range(13,25)
        for name in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
                     'mlp.gate_proj','mlp.up_proj','mlp.down_proj') for bank in BANKS for side in ('A','B'))
    if extra != expected:
        raise ValueError("unexpected adapter state inventory")
    if any(not torch.equal(current[name], value) for name, value in original.items()):
        raise ValueError("original text weights changed during recurrence installation")
    if any(dict(recurrent.named_parameters())[name] is not value for name, value in parameters.items()):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(recurrent)
    return recurrent
