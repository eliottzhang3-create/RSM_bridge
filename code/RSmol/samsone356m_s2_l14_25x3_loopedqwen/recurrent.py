"""LoopQwen gated_workspace on intact Samsone native32 blocks, whole sequence."""
from __future__ import annotations
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel, create_causal_mask
from .adapters import AdapterConfig, LoopAdapters, LoRALinear, LORA_TARGETS, lora_context
from .contract import CORE_START, CORE_END, PASSES, SCHEDULE


def state_summary(x):
    with torch.no_grad():
        rms = x.detach().square().mean(-1).sqrt()
        return {"rms_mean": float(rms.mean()), "rms_max": float(rms.max())}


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
        self.adapters = LoopAdapters(self.config.hidden_size, cfg)
        coda_end = CORE_END + min(cfg.coda_lora_layers, 32-CORE_END)
        for i in range(CORE_START, coda_end):
            core = i < CORE_END
            for parent, name in LORA_TARGETS:
                owner = getattr(self.layers[i], parent)
                setattr(owner, name, LoRALinear(getattr(owner, name), cfg.lora_rank if core else cfg.coda_lora_rank,
                                               cfg, conditioned=core))
        self.collect_diagnostics = False
        self.last_diagnostics = {}
        self.last_layer_trace, self.last_entry_trace, self.last_mixer_trace = (), (), ()
        self.last_lora_trace, self.last_final_norm_calls = (), 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, num_passes=None, **kwargs):
        if self.gradient_checkpointing or use_cache or self.config.use_cache or past_key_values is not None:
            raise ValueError("loopedqwen training requires no cache and no gradient checkpointing")
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise ValueError("use explicit recurrence probes rather than HF hidden-state collection")
        if "whisper_memory" in kwargs:
            raise ValueError("LoopQwen route has no encoder intermediate memory input")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.dtype != torch.float32:
            raise ValueError("FP32 residual states required")
        passes = PASSES if num_passes is None else num_passes
        if type(passes) is not int or not 1 <= passes <= self.adapter_config.t_max:
            raise ValueError("only trained depths T1..T3 are supported")
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position,
            past_key_values=None, position_ids=position_ids)
        pos_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        block_args = dict(attention_mask=causal_mask, position_ids=position_ids, past_key_value=None,
                          cache_position=cache_position, position_embeddings=pos_embeddings, **kwargs)
        trace, entries, mixers, loras = [], [], [], []
        diagnostics = {}
        # Frozen input+prelude+first core; LoRA is OFF even after adapters learn.
        with torch.no_grad():
            anchor = inputs_embeds
            for i in range(CORE_START):
                anchor = self.layers[i](anchor, **block_args)
                trace.append(i)
            previous = anchor
            for i in range(CORE_START, CORE_END):
                with lora_context(self.layers[i], active=False):
                    previous = self.layers[i](previous, **block_args)
                trace.append(i)
                loras.append((1, i, False, None, None))
        if self.collect_diagnostics:
            diagnostics.update(anchor=state_summary(anchor), pass1=state_summary(previous))
        for p in range(1, passes):
            pi, ri = p-1, passes-1-p
            hidden = self.adapters.workspace_entry(anchor, previous, pi, ri)
            entries.append((p+1, pi, ri))
            if self.collect_diagnostics:
                e = self.adapters.workspace_entry
                diagnostics[f"entry{p+1}"] = {**state_summary(hidden),
                    "state_gate_abs_max": float(torch.tanh(e.effective("g_state",pi,ri)).detach().abs().max()),
                    "mix_gate_abs_max": float(e.effective("g_mix",pi,ri).detach().abs().max())}
            for j, i in enumerate(range(CORE_START, CORE_END)):
                mix = self.adapters.mixers[j]
                hidden = mix(hidden, previous, pi, ri)
                mixers.append((p+1, i, pi, ri))
                with lora_context(self.layers[i], active=True, p_idx=pi, rem_idx=ri):
                    hidden = self.layers[i](hidden, **block_args)
                trace.append(i)
                loras.append((p+1, i, True, pi, ri))
                if self.collect_diagnostics:
                    g, dk = mix.effective(pi,ri)
                    diagnostics[f"pass{p+1}_L{i+1}"] = {**state_summary(hidden),
                        "gamma_abs_max": float(g.detach().abs().max()),
                        "delta_kappa_abs_max": float(dk.detach().abs().max())}
            previous = hidden  # M2 remains attached to the final loss.
        hidden = previous
        for i in range(CORE_END, 32):
            with lora_context(self.layers[i], active=passes > 1):
                hidden = self.layers[i](hidden, **block_args)
            trace.append(i)
            loras.append(("coda", i, passes > 1, None, None))
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_entry_trace = tuple(trace), tuple(entries)
        self.last_mixer_trace, self.last_lora_trace = tuple(mixers), tuple(loras)
        self.last_final_norm_calls, self.last_diagnostics = 1, diagnostics
        expected = tuple(range(CORE_START)) + tuple(range(CORE_START,CORE_END))*passes + tuple(range(CORE_END,32))
        if self.last_layer_trace != expected or (passes == PASSES and expected != SCHEDULE):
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
