"""56 logical KV slots for the trained schema102 LoRA/step-bias decoder.

Every core pass has independent cached K/V. Parameters and physical layer_idx
remain unchanged. Gate fusion is applied after EACH complete core pass, on all
currently evaluated sequence positions, including the first pass.
"""
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias import recurrent as training
from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.contract import SCHEDULE, CORE_START, CORE_END
from samsone356m_s2_multipass_option_logitnorm_lora_r8_stepbias.adapters import BANKS, bank_context, audit as audit_adapters


class CacheSlot:
    def __init__(self, cache, logical, physical):
        self.cache, self.logical, self.physical, self.calls = cache, logical, physical, 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError('unexpected/repeated physical attention cache update')
        self.calls += 1
        return self.cache.update(key, value, self.logical, cache_kwargs)


class CachedDecoder(training.RecurrentDecoder):
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, **kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):
            raise ValueError('cached concat gate evaluation requires eval/FP32/no AMP/no recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit layer/gate probes')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('specify exactly one input representation')
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.dtype != torch.float32 or inputs_embeds.shape[0] != 1:
            raise ValueError('FP32 batch1 evaluation required')
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if not use_cache:
            raise ValueError('use the original training decoder for the independent no-cache reference')
        if past_key_values is None:
            past_key_values = DynamicCache()
        if not isinstance(past_key_values, DynamicCache):
            raise ValueError('native DynamicCache required')
        seen = past_key_values.get_seq_length()
        if len(past_key_values) > 56 or any(past_key_values.get_seq_length(i) != seen for i in range(56)):
            raise ValueError('all 56 logical cache slots must have equal lengths')
        if cache_position is None:
            cache_position = torch.arange(seen, seen + inputs_embeds.shape[1], device=inputs_embeds.device)
        expected = torch.arange(seen, seen + inputs_embeds.shape[1], device=inputs_embeds.device)
        if not torch.equal(cache_position, expected):
            raise ValueError('noncontiguous native cache positions')
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position,
            past_key_values=past_key_values, position_ids=position_ids)
        rope = self.rotary_emb(inputs_embeds, position_ids)
        audit_adapters(self)
        hidden, previous, bank = inputs_embeds, None, None
        trace, gates, slots, adapters, biases = [], [], [], [], []
        for logical, physical in enumerate(SCHEDULE):
            if physical == CORE_START:
                bank = None if not gates else BANKS[len(gates)-1]
                if bank is not None:
                    hidden = hidden + self.step_biases[bank]
                    biases.append((bank, logical, physical))
                # The residual is the CURRENT pass input, including its bias.
                previous = hidden
            slot = CacheSlot(past_key_values, logical, physical)
            active = bank if CORE_START <= physical < CORE_END else None
            adapters.append((physical, active))
            if CORE_START <= physical < CORE_END:
                with bank_context(self.layers[physical], active):
                    hidden = self.layers[physical](hidden, attention_mask=causal_mask, position_ids=position_ids,
                        past_key_value=slot, cache_position=cache_position, position_embeddings=rope, **kwargs)
            else:
                hidden = self.layers[physical](hidden, attention_mask=causal_mask, position_ids=position_ids,
                    past_key_value=slot, cache_position=cache_position, position_embeddings=rope, **kwargs)
            if slot.calls != 1:
                raise ValueError('logical cache slot was not updated exactly once')
            trace.append(physical); slots.append(logical)
            if physical == CORE_END - 1:
                hidden = self.shared_gate(hidden, previous)
                gates.append(len(gates) + 1); previous = None
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_gate_trace = tuple(trace), tuple(gates)
        self.last_final_norm_calls = 1
        self.last_cache_trace = tuple(slots)
        self.last_cache_lengths = tuple(past_key_values.get_seq_length(i) for i in range(56))
        self.last_adapter_trace, self.last_step_bias_trace = tuple(adapters), tuple(biases)
        audit_adapters(self)
        if (self.last_layer_trace != SCHEDULE or self.last_gate_trace != (1, 2, 3)
                or self.last_step_bias_trace != (('pass2',25,13),('pass3',37,13))
                or self.last_cache_lengths != (seen + inputs_embeds.shape[1],)*56):
            raise ValueError('concat gate execution/cache trajectory differs')
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=past_key_values)


def enable(lm):
    decoder = lm.model
    if type(decoder) is not training.RecurrentDecoder or len(decoder.layers) != 32 or len(SCHEDULE) != 56:
        raise ValueError('cache adaptation requires the trained32-layer schema102 LoRA/step-bias decoder')
    audit_adapters(decoder)
    before = {n:id(p) for n, p in decoder.named_parameters()}
    decoder.__class__ = CachedDecoder
    if before != {n:id(p) for n, p in decoder.named_parameters()}:
        raise ValueError('cache adaptation replaced Parameters')
    lm.config.use_cache = True
    lm.generation_config.use_cache = True
    return decoder
