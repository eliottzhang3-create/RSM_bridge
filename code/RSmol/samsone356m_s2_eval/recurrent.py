"""Inference-only 56-slot cache for the unchanged trained Frozen Adapter modules.

Prefill follows training's audio/SEP/text recursion exactly. Incremental inputs
are text only: earlier audio/SEP KVs already belong to their own logical passes.
No physical layer_idx, Parameter, or trained adapter value is changed.
"""
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import create_causal_mask
from samsone356m_s2_l14_25x3_frozen_adapter import recurrent as training
from samsone356m_s2_l14_25x3_frozen_adapter.contract import SCHEDULE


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
                inputs_embeds=None, cache_position=None, use_cache=None, whisper_memory=None, **kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):
            raise ValueError('cached Frozen Adapter requires eval/FP32/no AMP/no recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit adapter probes')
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
        prefill = seen == 0
        if prefill and inputs_embeds.shape[1] <= 52:
            raise ValueError('prefill requires native audio50/twoSEP/text layout')
        # Memory is scoped to one public generation call by runtime.generate.
        # Explicit memory is useful for independent decoder numerical tests.
        if whisper_memory is not None:
            if (whisper_memory.shape != (1, 4, self.adapter_config.memory_tokens, self.adapter_config.audio_width)
                    or whisper_memory.dtype != torch.float32 or not torch.isfinite(whisper_memory).all()):
                raise ValueError('invalid aligned Whisper memory shape/dtype/values')
            memory = self.adapters.whisper(whisper_memory)
            kv = self.adapters.entry.cross_attention.prepare(memory)
        else:
            kv = getattr(self, '_eval_memory_kv', None)
        if kv is None or any(v.dtype != torch.float32 or v.shape[0] != 1 for v in kv):
            raise ValueError('aligned per-sample Whisper memory is required')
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
        trace, slots, entries, audio_calls, mixers = [], [], [], [], []

        def block(hidden, physical):
            slot = CacheSlot(past_key_values, len(trace), physical)
            hidden = self.layers[physical](hidden, attention_mask=causal_mask,
                position_ids=position_ids, past_key_value=slot, cache_position=cache_position,
                position_embeddings=rope, **kwargs)
            if slot.calls != 1:
                raise ValueError('logical cache slot was not updated once')
            slots.append(len(trace)); trace.append(physical)
            return hidden

        anchor = inputs_embeds
        for physical in range(13):
            anchor = block(anchor, physical)
        original_audio = self.adapters.audio_input(inputs_embeds[:, 1:51]) if prefill else None
        previous = None
        for pass_index in range(3):
            # On incremental calls all current positions are new text, including
            # one-token calls; slicing at52 would silently discard the token.
            anchor_text = anchor[:, 52:] if prefill else anchor
            previous_text = previous[:, 52:] if prefill and previous is not None else previous
            text = anchor_text if pass_index == 0 else self.adapters.entry(
                anchor_text, previous_text, kv, pass_index - 1)
            if pass_index:
                entries.append(pass_index + 1)
            if prefill:
                audio = self.adapters.audio(original_audio,
                    anchor[:, 1:51] if pass_index == 0 else previous[:, 1:51], first=pass_index == 0)
                audio_calls.append(pass_index + 1)
                hidden = torch.cat((anchor[:, :1], audio, anchor[:, 51:52], text), 1)
            else:
                hidden = text
            for offset, physical in enumerate(range(13, 25)):
                if pass_index:
                    mixed = self.adapters.mixers[offset](hidden[:, 52:] if prefill else hidden,
                                                          previous_text, pass_index - 1)
                    hidden = torch.cat((hidden[:, :52], mixed), 1) if prefill else mixed
                    mixers.append((pass_index + 1, physical))
                hidden = block(hidden, physical)
            previous = hidden
        for physical in range(25, 32):
            hidden = block(hidden, physical)
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_cache_trace = tuple(trace), tuple(slots)
        self.last_entry_trace, self.last_audio_trace = tuple(entries), tuple(audio_calls)
        self.last_mixer_trace, self.last_final_norm_calls = tuple(mixers), 1
        self.last_cache_lengths = tuple(past_key_values.get_seq_length(i) for i in range(56))
        self.last_prefill = prefill
        if (self.last_layer_trace != SCHEDULE or self.last_entry_trace != (2, 3)
                or len(mixers) != 24 or self.last_cache_lengths != (seen + inputs_embeds.shape[1],)*56):
            raise ValueError('Frozen Adapter execution/cache trajectory differs')
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=past_key_values)


def enable(lm):
    decoder = lm.model
    if type(decoder) is not training.RecurrentDecoder:
        raise ValueError('cache adaptation requires the original trained Frozen Adapter decoder')
    before = {n:id(p) for n, p in decoder.named_parameters()}
    decoder.__class__ = CachedDecoder
    if before != {n:id(p) for n, p in decoder.named_parameters()}:
        raise ValueError('cache adaptation replaced Parameters')
    lm.config.use_cache = True
    lm.generation_config.use_cache = True
    return decoder
