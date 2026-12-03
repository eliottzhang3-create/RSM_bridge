"""Frozen native blocks with shared LoRA, audio feedback and text adapters."""
from __future__ import annotations
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel, create_causal_mask
from .adapters import AdapterConfig, FrozenAdapters, LORA_TARGETS, LoRALinear
from .contract import CORE_START, CORE_END, PASSES, SCHEDULE

AUDIO_SLICE = slice(1, 51)
TEXT_START = 52


class RecurrentDecoder(LlamaModel):
    def __init__(self, native, cfg):
        if transformers_version != "4.54.1":
            raise RuntimeError("this native Llama adapter requires transformers==4.54.1")
        if len(native.layers) != 32 or native.config.num_hidden_layers != 32:
            raise ValueError("full native 32-layer LM required")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.adapter_config = cfg
        self.adapters = FrozenAdapters(self.config.hidden_size, cfg)
        for layer in self.layers[CORE_START:CORE_END]:
            for parent, name in LORA_TARGETS:
                target = getattr(layer, parent)
                setattr(target, name, LoRALinear(getattr(target, name), cfg))
        self.last_layer_trace, self.last_entry_trace, self.last_audio_trace = (), (), ()
        self.last_mixer_trace, self.last_final_norm_calls = (), 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, whisper_memory=None, **kwargs):
        if self.gradient_checkpointing or use_cache or self.config.use_cache or past_key_values is not None:
            raise ValueError("frozen adapter route requires no cache and no gradient checkpointing")
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise ValueError("use explicit recurrence probes rather than HF hidden-state collection")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.dtype != torch.float32 or inputs_embeds.shape[1] <= TEXT_START:
            raise ValueError("FP32 native audio50/twoSEP/text layout required")
        if whisper_memory is None or whisper_memory.shape[:2] != (inputs_embeds.shape[0], 4):
            raise ValueError("explicit aligned Whisper block memory required")
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position,
            past_key_values=None, position_ids=position_ids)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        block_args = dict(attention_mask=causal_mask, position_ids=position_ids, past_key_value=None,
                          cache_position=cache_position, position_embeddings=position_embeddings, **kwargs)
        trace, entries, audio_trace, mixers = [], [], [], []
        with torch.no_grad():
            anchor = inputs_embeds
            for physical in range(CORE_START):
                anchor = self.layers[physical](anchor, **block_args)
                trace.append(physical)
        memory = self.adapters.whisper(whisper_memory)
        kv = self.adapters.entry.cross_attention.prepare(memory)
        original_audio = self.adapters.audio_input(inputs_embeds[:, AUDIO_SLICE])
        previous = None
        for pass_index in range(PASSES):
            text = anchor[:, TEXT_START:] if pass_index == 0 else self.adapters.entry(
                anchor[:, TEXT_START:], previous[:, TEXT_START:], kv, pass_index - 1)
            if pass_index:
                entries.append(pass_index + 1)
            audio = self.adapters.audio(original_audio,
                anchor[:, AUDIO_SLICE] if pass_index == 0 else previous[:, AUDIO_SLICE], first=pass_index == 0)
            audio_trace.append(pass_index + 1)
            # SEP resets to H13, outside both projectors and alpha fusion.
            hidden = torch.cat((anchor[:, :1], audio, anchor[:, 51:52], text), 1)
            for offset, physical in enumerate(range(CORE_START, CORE_END)):
                if pass_index:
                    mixed = self.adapters.mixers[offset](hidden[:, TEXT_START:], previous[:, TEXT_START:], pass_index - 1)
                    hidden = torch.cat((hidden[:, :TEXT_START], mixed), 1)
                    mixers.append((pass_index + 1, physical))
                hidden = self.layers[physical](hidden, **block_args)
                trace.append(physical)
            previous = hidden  # Full BPTT, including pass1 LoRA/audio feedback.
        for physical in range(CORE_END, 32):
            hidden = self.layers[physical](hidden, **block_args)
            trace.append(physical)
        hidden = self.norm(hidden)  # Frozen coda/norm still transmit gradients.
        self.last_layer_trace = tuple(trace)
        self.last_entry_trace, self.last_audio_trace = tuple(entries), tuple(audio_trace)
        self.last_mixer_trace, self.last_final_norm_calls = tuple(mixers), 1
        if self.last_layer_trace != SCHEDULE or self.last_entry_trace != (2, 3):
            raise RuntimeError("recurrent execution trace differs")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm, cfg=AdapterConfig()):
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError("refusing to reinstall/reset trained adapters")
    original = {id(p) for p in lm.model.parameters()}
    recurrent = RecurrentDecoder(lm.model, cfg).to(device=lm.model.embed_tokens.weight.device, dtype=torch.float32)
    if not original.issubset({id(p) for p in recurrent.parameters()}):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(recurrent)
    return recurrent
