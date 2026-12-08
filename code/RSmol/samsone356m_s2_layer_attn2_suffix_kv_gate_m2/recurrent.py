"""Seventeen layer-local suffix attention repeats; one FFN in every native block."""
import torch
from torch import nn
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel
from .adapters import AdapterConfig, MultiLoRALinear, LORA_TARGETS, consume_reference_draw, attention_bank
from .contract import LOOP_LAYERS, MAX_PADDED_TOKENS, SCHEDULE, ATTENTION_SCHEDULE


class PrefixSlot:
    """Fresh single-update cache, native post-RoPE keys and attached autograd.

    clone prevents storage aliasing with the first full-sequence KV. The second
    container holds only this layer's immutable first-pass prefix, never S1 KV.
    No cache or graph-attached hidden state is retained on the model.
    """
    def __init__(self, physical, prefix_length, prefix=None):
        self.physical, self.prefix_length = physical, prefix_length
        self.prefix, self.calls, self.output_length = prefix, 0, None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError("unexpected layer or reused cache container")
        self.calls += 1
        if self.prefix is None:
            self.prefix = (key[:, :, :self.prefix_length].clone(), value[:, :, :self.prefix_length].clone())
            combined = key, value
        else:
            pk, pv = self.prefix
            if pk.shape[-2] != self.prefix_length or pv.shape != pk.shape:
                raise ValueError("second attention requires only original prefix KV")
            combined = torch.cat((pk, key), dim=-2), torch.cat((pv, value), dim=-2)
        self.output_length = combined[0].shape[-2]
        return combined


def causal_mask(attention, query_start, query_length, dtype):
    """Physical causal positions; pads never visible to valid queries."""
    width = attention.shape[1]
    keys = torch.arange(width, device=attention.device)
    queries = torch.arange(query_start, query_start + query_length, device=attention.device)
    valid = attention.bool()
    qvalid = valid[:, query_start:query_start + query_length]
    allowed = (keys[None, None, :] <= queries[None, :, None]) & valid[:, None, :]
    # Dummy self key avoids all-masked padded-query rows; outputs are zeroed.
    allowed = allowed | ((~qvalid)[:, :, None] & (keys[None, None, :] == queries[None, :, None]))
    return torch.zeros((attention.shape[0], 1, query_length, width), device=attention.device,
                       dtype=dtype).masked_fill(~allowed[:, None], float("-inf"))


def masked_rms(x, valid):
    return float(x.detach()[valid].float().square().mean().sqrt())


def repeated_attention_block(layer, hidden, gate_logit, prefix_length, valid, fullmask, suffixmask,
                             position_ids, rope):
    """Native attention residual -> gated suffix attention residual -> one FFN."""
    i, p = layer.self_attn.layer_idx, prefix_length
    physical_positions = torch.arange(hidden.shape[1], device=hidden.device)
    first_cache = PrefixSlot(i, p)
    with attention_bank(layer.self_attn, "primary"):
        first_attention, _ = layer.self_attn(layer.input_layernorm(hidden),
            attention_mask=fullmask, position_ids=position_ids, past_key_value=first_cache,
            use_cache=True, cache_position=physical_positions, position_embeddings=rope)
    first = (hidden + first_attention) * valid[:, :, None]
    second_input = first[:, p:]
    second_cache = PrefixSlot(i, p, first_cache.prefix)
    with attention_bank(layer.self_attn, "attn_t2"):
        second_attention, _ = layer.self_attn(layer.input_layernorm(second_input),
            attention_mask=suffixmask, position_ids=position_ids[:, p:], past_key_value=second_cache,
            use_cache=True, cache_position=physical_positions[p:],
            position_embeddings=tuple(x[:, p:] for x in rope))
    gate = gate_logit.sigmoid()
    update = gate * second_attention
    second = (second_input + update) * valid[:, p:, None]
    before_ffn = torch.cat((first[:, :p], second), dim=1)
    output = before_ffn + layer.mlp(layer.post_attention_layernorm(before_ffn))
    return output, dict(layer=i, first_input=hidden, first=first, second_input=second_input,
        second_attention=second_attention, gate=gate, update=update, before_ffn=before_ffn,
        prefix=first_cache.prefix, first_cache=first_cache, second_cache=second_cache)


class LayerAttentionDecoder(LlamaModel):
    def __init__(self, native, cfg):
        if transformers_version != "4.54.1" or len(native.layers) != 32:
            raise ValueError("requires native32 Llama and transformers==4.54.1")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.adapter_config = cfg
        # Identical primary draw order and post-init global CPU RNG to baseline.
        consume_reference_draw((self.config.hidden_size, self.config.hidden_size))
        for i, layer in enumerate(self.layers):
            for parent, name in LORA_TARGETS:
                owner = getattr(layer, parent)
                setattr(owner, name, MultiLoRALinear(getattr(owner, name), cfg, 17 <= i < 28))
        # Extra A matrices get reproducible draws without shifting primary A or
        # callers' training RNG. No CUDA RNG is inspected during CPU admission.
        with torch.random.fork_rng(devices=[]):
            for i in LOOP_LAYERS:
                for _, name in LORA_TARGETS[:4]:
                    getattr(self.layers[i].self_attn, name).add_second_attention(cfg)
        self.attention_gate_logits = nn.ParameterDict({str(i): nn.Parameter(
            torch.full((1, 1, self.config.hidden_size), cfg.gate_logit_init)) for i in LOOP_LAYERS})
        self.collect_diagnostics = False
        self.last_diagnostics, self.last_layer_trace, self.last_attention_trace = {}, (), ()
        self.last_cache_audit, self.last_final_norm_calls = (), 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=False, prefix_length=None,
                observer=None, **kwargs):
        if self.gradient_checkpointing or past_key_values is not None or use_cache:
            raise ValueError("only internal differentiable caches; no cross-forward cache/recomputation")
        if kwargs:
            raise ValueError("unsupported attention2 argument: " + ",".join(sorted(kwargs)))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one input representation required")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, width, _ = hidden.shape
        if (hidden.dtype != torch.float32 or type(prefix_length) is not int or not 0 < prefix_length < width
                or width > MAX_PADDED_TOKENS):
            raise ValueError("invalid FP32 split geometry")
        if attention_mask is None or attention_mask.shape != (batch, width) or not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
            raise ValueError("explicit binary split-aligned attention mask required")
        p = prefix_length
        valid = attention_mask.bool()
        if (not bool(valid[:, p-1].all()) or not bool(valid[:, p].all())
                or bool((valid[:, :p-1] & ~valid[:, 1:p]).any())
                or bool((~valid[:, p:-1] & valid[:, p+1:]).any())):
            raise ValueError("prefix must left pad; suffix must right pad; both nonempty")
        expected_positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        if position_ids is None:
            position_ids = expected_positions
        if not torch.equal(position_ids, expected_positions):
            raise ValueError("RoPE positions must exclude each sample's left pads")
        physical_positions = torch.arange(width, device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position, physical_positions):
            raise ValueError("physical positions must be contiguous")
        fullmask = causal_mask(attention_mask, 0, width, hidden.dtype)
        suffixmask = causal_mask(attention_mask, p, width-p, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        hidden = hidden * valid[:, :, None]
        trace, attention_trace, cache_audit, details = [], [], [], {}
        for i, layer in enumerate(self.layers):
            if i not in LOOP_LAYERS:
                hidden = layer(hidden, attention_mask=fullmask, position_ids=position_ids, past_key_value=None,
                    use_cache=False, cache_position=physical_positions, position_embeddings=rope)
                attention_trace.append((i, "primary"))
            else:
                hidden, parts = repeated_attention_block(layer, hidden, self.attention_gate_logits[str(i)],
                    p, valid, fullmask, suffixmask, position_ids, rope)
                attention_trace.extend(((i, "primary"), (i, "attn_t2")))
                for step, slot in enumerate((parts["first_cache"], parts["second_cache"]), 1):
                    if slot.calls != 1 or slot.output_length != width:
                        raise ValueError("attention cache update/length differs from split contract")
                    cache_audit.append((i, step, p, slot.output_length))
                if observer is not None:
                    observer("attention_repeat", parts)
                if self.collect_diagnostics:
                    with torch.no_grad():
                        logits = self.attention_gate_logits[str(i)]
                        gate = parts["gate"]
                        details[str(i+1)] = dict(gate_logit_min=float(logits.min()), gate_logit_max=float(logits.max()),
                            gate_min=float(gate.min()), gate_max=float(gate.max()), gate_mean=float(gate.mean()),
                            second_input_rms=masked_rms(parts["second_input"], valid[:, p:]),
                            second_attention_rms=masked_rms(parts["second_attention"], valid[:, p:]),
                            gated_update_rms=masked_rms(parts["update"], valid[:, p:]))
            hidden = hidden * valid[:, :, None]
            trace.append(i)
            if observer is not None:
                observer("block", (i, hidden))
        hidden = self.norm(hidden) * valid[:, :, None]
        self.last_layer_trace, self.last_attention_trace = tuple(trace), tuple(attention_trace)
        self.last_cache_audit, self.last_final_norm_calls = tuple(cache_audit), 1
        if self.last_layer_trace != SCHEDULE or self.last_attention_trace != ATTENTION_SCHEDULE:
            raise ValueError("layer/attention execution trajectory differs")
        self.last_diagnostics = {}
        if self.collect_diagnostics:
            with torch.no_grad():
                self.last_diagnostics = dict(block_calls=32, attention_calls=49, ffn_calls=32,
                    prefix_cache_layers=len(LOOP_LAYERS), final_norm_calls=1, prefix_width=p,
                    suffix_width=width-p, valid_suffix_tokens=int(valid[:, p:].sum()), layers_one_based=details,
                    final_suffix_rms=masked_rms(hidden[:, p:], valid[:, p:]),
                    statistics="rank0_last_micro_valid_tokens_only", mode="layer_local_attention2")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm, cfg=AdapterConfig()):
    if isinstance(lm.model, LayerAttentionDecoder):
        raise ValueError("refusing to reinstall/reset adapters")
    original = {id(p) for p in lm.model.parameters()}
    decoder = LayerAttentionDecoder(lm.model, cfg).to(device=lm.model.embed_tokens.weight.device, dtype=torch.float32)
    if not original.issubset({id(p) for p in decoder.parameters()}):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(decoder)
    return decoder
