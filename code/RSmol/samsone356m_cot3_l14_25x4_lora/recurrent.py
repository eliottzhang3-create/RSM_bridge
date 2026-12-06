"""Native causal blocks, four independent LoRA banks and four supervised exits."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.func import functional_call
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel, create_causal_mask

from .contract import CORE_START, CORE_END, PHYSICAL_LAYERS, PASSES

TARGETS = (('self_attn', 'q_proj'), ('self_attn', 'k_proj'), ('self_attn', 'v_proj'), ('self_attn', 'o_proj'),
           ('mlp', 'gate_proj'), ('mlp', 'up_proj'), ('mlp', 'down_proj'))


class SharedChannelGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(2 * width, width, dtype=torch.float32)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, -2.)

    def forward(self, candidate, previous):
        gate = torch.sigmoid(self.linear(torch.cat((candidate, previous), dim=-1)))
        return gate * candidate + (1. - gate) * previous


class LowRank(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.a = nn.Parameter(torch.empty(8, layer.in_features, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(layer.out_features, 8, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self):
        return 2. * (self.b @ self.a)


def bank(layer):
    return nn.ModuleDict({part + '__' + name: LowRank(getattr(getattr(layer, part), name)) for part, name in TARGETS})


class RecurrentDecoder(LlamaModel):
    def __init__(self, native):
        if transformers_version != '4.54.1':
            raise RuntimeError('this native Llama adapter requires transformers==4.54.1')
        if len(native.layers) != PHYSICAL_LAYERS or native.config.num_hidden_layers != PHYSICAL_LAYERS:
            raise ValueError('retain all 32 physical layers')
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            self.shared_gate = SharedChannelGate(self.config.hidden_size)
            self.loop_loras = nn.ModuleList([nn.ModuleList([bank(self.layers[i]) for i in range(CORE_START, CORE_END)]) for _ in range(PASSES)])
            self.step_loras = nn.ModuleList([bank(self.layers[i]) for i in range(CORE_END, PHYSICAL_LAYERS)])
        self.to(device=self.embed_tokens.weight.device)
        self.last_trace, self.last_gate_trace, self.last_final_norm_calls = (), (), 0

    def setup(self, inputs_embeds, attention_mask, position_ids=None, cache_position=None):
        if self.gradient_checkpointing or self.config.use_cache:
            raise ValueError('training requires no cache/recomputation')
        if inputs_embeds.dtype != torch.float32:
            raise ValueError('FP32 hidden states required')
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds, attention_mask=attention_mask,
                                  cache_position=cache_position, past_key_values=None, position_ids=position_ids)
        rotary = self.rotary_emb(inputs_embeds, position_ids)
        return dict(attention_mask=mask, position_ids=position_ids, past_key_value=None,
                    cache_position=cache_position, position_embeddings=rotary)

    def block(self, index, hidden, kwargs, adapters=None):
        layer = self.layers[index]
        if adapters is None:
            return layer(hidden, **kwargs)
        # Effective weights are differentiable expressions, not mutations of
        # the shared native Parameter objects. Base and LoRA receive gradients.
        weights = {part + '.' + name + '.weight': getattr(getattr(layer, part), name).weight +
                   adapters[part + '__' + name]() for part, name in TARGETS}
        return functional_call(layer, weights, (hidden,), kwargs, strict=False)

    def forward_joint(self, inputs_embeds, attention_mask, batch_size):
        if inputs_embeds.shape[0] != 4 * batch_size:
            raise ValueError('four teacher-forcing streams per original sample are required')
        hidden, outputs, trace = inputs_embeds, [], []
        kwargs = self.setup(hidden, attention_mask)
        for index in range(CORE_START):
            hidden = self.block(index, hidden, kwargs)
            trace.append(('prefix', 0, index))
        for phase in range(4):
            kwargs = self.setup(hidden, attention_mask)
            previous = hidden
            for index in range(CORE_START, CORE_END):
                hidden = self.block(index, hidden, kwargs, self.loop_loras[phase][index - CORE_START])
                trace.append(('loop', phase + 1, index))
            hidden = self.shared_gate(hidden, previous)
            exit_hidden, exit_mask = hidden[:batch_size], attention_mask[:batch_size]
            tail_kwargs = self.setup(exit_hidden, exit_mask)
            for index in range(CORE_END, PHYSICAL_LAYERS):
                adapters = self.step_loras[index - CORE_END] if phase < 3 else None
                exit_hidden = self.block(index, exit_hidden, tail_kwargs, adapters)
                trace.append(('tail', phase + 1, index))
            outputs.append(self.norm(exit_hidden))
            # Tail output never enters another loop; no recurrent state detach.
            hidden, attention_mask = hidden[batch_size:], attention_mask[batch_size:]
        self.last_trace, self.last_gate_trace, self.last_final_norm_calls = tuple(trace), (1, 2, 3, 4), 4
        expected = tuple(('prefix', 0, i) for i in range(CORE_START)) + tuple(
            entry for phase in range(PASSES) for entry in (
                *(('loop', phase+1, i) for i in range(CORE_START, CORE_END)),
                *(('tail', phase+1, i) for i in range(CORE_END, PHYSICAL_LAYERS))))
        if self.last_trace != expected:
            raise RuntimeError('four-exit native32 trajectory differs')
        return outputs

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, **kwargs):
        """Answer-only reference path: four loops and no step-tail LoRA."""
        if use_cache or past_key_values is not None or (input_ids is None) == (inputs_embeds is None):
            raise ValueError('specify one input; this training/reference path has no cache')
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds
        kw = self.setup(hidden, attention_mask, position_ids, cache_position)
        for index in range(CORE_START):
            hidden = self.block(index, hidden, kw)
        for phase in range(4):
            previous = hidden
            for index in range(CORE_START, CORE_END):
                hidden = self.block(index, hidden, kw, self.loop_loras[phase][index - CORE_START])
            hidden = self.shared_gate(hidden, previous)
        for index in range(CORE_END, PHYSICAL_LAYERS):
            hidden = self.block(index, hidden, kw)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=None)


def install(lm):
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError('refusing to reinstall trained adapters')
    original, parameters = lm.model.state_dict(), dict(lm.model.named_parameters())
    decoder = RecurrentDecoder(lm.model)
    current = decoder.state_dict()
    if any(not torch.equal(current[k], v) for k, v in original.items()):
        raise ValueError('original decoder weights changed during installation')
    if any(dict(decoder.named_parameters())[k] is not v for k, v in parameters.items()):
        raise ValueError('original Parameter identity changed')
    lm.set_decoder(decoder)
    return decoder
