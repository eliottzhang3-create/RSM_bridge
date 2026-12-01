"""Official LoopRes sources/update sums on unchanged pretrained Llama modules.

L1..10 -> [L11..16, L17..22] x3 -> readout -> L23..30 -> final norm.
Only core sub-layer residual connections change. Native 4.54.1 mask/RoPE,
attention and MLP modules, Parameter objects and physical layer IDs survive.
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer, LlamaModel, LlamaPreTrainedModel, LlamaRMSNorm, create_causal_mask,
)

from .contract import SCHEDULE, SEED
from .read import LoopResRead

FIRST, LAST, LOOPS, BLOCKS, WINDOW = 10, 22, 3, 2, 1
BLOCK_SIZE = (LAST - FIRST) // BLOCKS
QUERY_NAMES = ("loopres_attn_query", "loopres_attn_content_query",
               "loopres_mlp_query", "loopres_mlp_content_query")


def adapter_parameter_count(width):
    return width * (4*(LAST-FIRST)*LOOPS + 2*(LAST-FIRST) + 4 + 2*LOOPS*BLOCKS)


def is_adapter_name(name):
    return name.startswith("loopres.") or ".loopres." in name or ".loopres_" in name


class LoopResLayer(LlamaDecoderLayer):
    def forward(self, hidden_states, *, sources, step, update_key, reader,
                read_trace, **attention):
        # A block starts with None, not P/zero; the residual here is its partial
        # sum of attention/MLP UPDATES, not the source-weighted input.
        label = f"U{step+1}.{(self.self_attn.layer_idx-FIRST)//BLOCK_SIZE+1}"
        pairs = sources if hidden_states is None else (*sources, (hidden_states, update_key, label))
        read_trace.append((step+1, self.self_attn.layer_idx, "attention", tuple(p[2] for p in pairs)))
        value = reader(pairs, self.loopres_attn_query[step], self.loopres_attn_content_query[step],
                       self.loopres_attn_norm)
        update = self.self_attn(hidden_states=self.input_layernorm(value), **attention)[0]
        hidden_states = update if hidden_states is None else hidden_states + update
        pairs = (*sources, (hidden_states, update_key, label))
        read_trace.append((step+1, self.self_attn.layer_idx, "mlp", tuple(p[2] for p in pairs)))
        value = reader(pairs, self.loopres_mlp_query[step], self.loopres_mlp_content_query[step],
                       self.loopres_mlp_norm)
        return hidden_states + self.mlp(self.post_attention_layernorm(value))


class LoopResiduals(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.output_query = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.output_content_query = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.output_norm = LlamaRMSNorm(width, eps=eps).float()
        self.prelude_key = nn.Parameter(torch.randn(width, dtype=torch.float32))
        self.block_keys = nn.ModuleList(nn.ParameterList(
            nn.Parameter(torch.randn(width, dtype=torch.float32)) for _ in range(BLOCKS)) for _ in range(LOOPS))
        self.update_keys = nn.ModuleList(nn.ParameterList(
            nn.Parameter(torch.randn(width, dtype=torch.float32)) for _ in range(BLOCKS)) for _ in range(LOOPS))
        self.reader = LoopResRead()


class RecurrentDecoder(LlamaModel):
    def __init__(self, native):
        if transformers_version != "4.54.1":
            raise RuntimeError("this isolated native Llama adapter requires transformers==4.54.1")
        if len(native.layers) != 30 or native.config.num_hidden_layers != 30:
            raise ValueError("retain all thirty original physical layers")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        width, eps, device = self.config.hidden_size, self.config.rms_norm_eps, self.embed_tokens.weight.device
        # New parameters are deterministic across ranks; external RNG unchanged.
        # No post_init or reinitialization of any adopted pretrained parameter.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            for layer in self.layers[FIRST:LAST]:
                layer.__class__ = LoopResLayer
                for name in QUERY_NAMES:
                    setattr(layer, name, nn.ParameterList(nn.Parameter(
                        torch.zeros(width, dtype=torch.float32, device=device)) for _ in range(LOOPS)))
                layer.loopres_attn_norm = LlamaRMSNorm(width, eps=eps).float().to(device)
                layer.loopres_mlp_norm = LlamaRMSNorm(width, eps=eps).float().to(device)
            self.loopres = LoopResiduals(width, eps).to(device)
        self.last_layer_trace, self.last_block_trace, self.last_read_trace = (), (), ()
        self.last_final_norm_calls = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, cache_position=None,
                use_cache=None, **kwargs):
        if self.gradient_checkpointing or use_cache or self.config.use_cache or past_key_values is not None:
            raise ValueError("LoopRes training requires no cache and no gradient checkpointing")
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise ValueError("use explicit LoopRes probes rather than HF hidden-state collection")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.dtype != torch.float32:
            raise ValueError("LoopRes residuals and reads must remain FP32")
        self.last_layer_trace, self.last_block_trace, self.last_read_trace = (), (), ()
        self.last_final_norm_calls = 0
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = create_causal_mask(config=self.config, input_embeds=inputs_embeds,
            attention_mask=attention_mask, cache_position=cache_position,
            past_key_values=None, position_ids=position_ids)
        attention = dict(attention_mask=causal_mask, position_ids=position_ids,
            past_key_value=None, cache_position=cache_position,
            position_embeddings=self.rotary_emb(inputs_embeds, position_ids), **kwargs)
        trace, block_trace, reads = [], [], []
        prelude = inputs_embeds
        for physical in range(FIRST):
            prelude = self.layers[physical](prelude, **attention)
            trace.append(physical)
        window = [(prelude, self.loopres.prelude_key, "P")]
        for step in range(LOOPS):
            blocks = []
            for block in range(BLOCKS):
                partial = None
                sources = (*window, *blocks)
                for physical in range(FIRST+block*BLOCK_SIZE, FIRST+(block+1)*BLOCK_SIZE):
                    partial = self.layers[physical](partial, sources=sources, step=step,
                        update_key=self.loopres.update_keys[step][block], reader=self.loopres.reader,
                        read_trace=reads, **attention)
                    trace.append(physical)
                blocks.append((partial, self.loopres.block_keys[step][block], f"B{step+1}.{block+1}"))
                block_trace.append((step+1, block+1, len(trace)))
            if step+1 < LOOPS:
                window += blocks
                if step >= WINDOW:
                    del window[1:1+BLOCKS]
        sources = (*window, *blocks)
        reads.append((LOOPS, -1, "readout", tuple(p[2] for p in sources)))
        hidden = self.loopres.reader(sources, self.loopres.output_query,
            self.loopres.output_content_query, self.loopres.output_norm)
        for physical in range(LAST, 30):
            hidden = self.layers[physical](hidden, **attention)
            trace.append(physical)
        hidden = self.norm(hidden)
        self.last_layer_trace, self.last_block_trace, self.last_read_trace = tuple(trace), tuple(block_trace), tuple(reads)
        self.last_final_norm_calls = 1
        if (self.last_layer_trace != SCHEDULE or len(reads) != 73
                or reads[-1][-1] != ("P", "B2.1", "B2.2", "B3.1", "B3.2")
                or max(len(r[-1]) for r in reads) > 5):
            raise RuntimeError("LoopRes execution/source trace differs")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm):
    if isinstance(lm.model, RecurrentDecoder) or any(is_adapter_name(n) or "shared_gate" in n for n in lm.model.state_dict()):
        raise ValueError("refusing to reinstall/reset adapters or adopt a gated decoder")
    original = lm.model.state_dict()
    parameters = dict(lm.model.named_parameters())
    recurrent = RecurrentDecoder(lm.model)
    current = recurrent.state_dict()
    additions = set(current) - set(original)
    if (not additions or any(not is_adapter_name(n) for n in additions)
            or sum(p.numel() for n, p in recurrent.named_parameters() if is_adapter_name(n))
                != adapter_parameter_count(lm.config.hidden_size)):
        raise ValueError("unexpected LoopRes adapter state inventory")
    if any(not torch.equal(current[name], value) for name, value in original.items()):
        raise ValueError("original text weights changed during LoopRes installation")
    if any(dict(recurrent.named_parameters())[name] is not value for name, value in parameters.items()):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(recurrent)
    return recurrent
