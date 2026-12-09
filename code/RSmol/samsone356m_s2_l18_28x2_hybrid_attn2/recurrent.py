"""Nested two-pass core and two-pass layer attention with attached mixed-prefix KV."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel
from .adapters import AdapterConfig, HybridAdapters, MultiLoRALinear, LORA_TARGETS, lora_context
from .contract import (AUDIO_PREFIX, CORE_START, CORE_END, INNER_LAYERS, LATE_LAYERS,
                       BLOCK_SCHEDULE, ATTENTION_SCHEDULE, MAX_PADDED_TOKENS, gate_key)


class CaptureSlot:
    """One native post-RoPE update; optional immutable physical prefix.

    combined lives only in this forward. prefix() clones preserve autograd and
    avoid storage aliasing. No mutable DynamicCache append chain is shared.
    """
    def __init__(self, physical, start, prefix=None):
        self.physical, self.start, self.seed = physical, start, prefix
        self.calls, self.combined = 0, None
        if (prefix is None) != (start == 0):
            raise ValueError("cache prefix must cover exactly physical positions before query start")

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if self.calls or layer_idx != self.physical:
            raise ValueError("reused cache container or mismatched physical layer")
        if key.shape != value.shape:
            raise ValueError("KV geometry mismatch")
        if self.seed is None:
            combined = key, value
        else:
            pk, pv = self.seed
            if pk.shape[-2] != self.start or pk.shape != pv.shape:
                raise ValueError("cache seed length differs from physical query start")
            combined = torch.cat((pk, key), -2), torch.cat((pv, value), -2)
        self.calls += 1
        self.combined = combined
        return combined

    def prefix(self, end):
        if self.calls != 1 or not 0 < end < self.combined[0].shape[-2]:
            raise ValueError("prefix slicing requires a completed full KV view")
        return tuple(v[:, :, :end].clone() for v in self.combined)


def causal_mask(attention, start, length, dtype):
    width = attention.shape[1]
    k = torch.arange(width, device=attention.device)
    q = torch.arange(start, start+length, device=attention.device)
    valid = attention.bool()
    qvalid = valid[:, start:start+length]
    allowed = (k[None, None, :] <= q[None, :, None]) & valid[:, None, :] & qvalid[:, :, None]
    allowed |= (~qvalid)[:, :, None] & (k[None, None, :] == q[None, :, None])
    return torch.zeros((attention.shape[0], 1, length, width), device=attention.device,
                       dtype=dtype).masked_fill(~allowed[:, None], float("-inf"))


def masked_rms(x, valid):
    return float(x.detach().float()[valid.bool()].square().mean().sqrt())


class RecurrentDecoder(LlamaModel):
    def __init__(self, native, cfg):
        if transformers_version != "4.54.1" or len(native.layers) != 32:
            raise ValueError("requires native32 Llama and transformers==4.54.1")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.adapter_config = cfg
        self.adapters = HybridAdapters(self.config.hidden_size, cfg)
        # Retain the original delta route's primary initialization draw order.
        for i, layer in enumerate(self.layers):
            for parent, name in LORA_TARGETS:
                owner = getattr(layer, parent)
                setattr(owner, name, MultiLoRALinear(getattr(owner, name), cfg, CORE_START <= i < CORE_END))
        # Additional paths never perturb primary A or caller's global CPU RNG.
        with torch.random.fork_rng(devices=[]):
            for i, layer in enumerate(self.layers):
                for parent, name in LORA_TARGETS:
                    module = getattr(getattr(layer, parent), name)
                    if CORE_START <= i < CORE_END:
                        module.add_bank("outer_g2", cfg.outer_rank, cfg.outer_alpha, cfg.outer_dropout)
                    if i in INNER_LAYERS and parent == "self_attn":
                        module.add_bank("inner_g1", cfg.inner_rank, cfg.inner_alpha, cfg.inner_dropout)
                        if CORE_START <= i < CORE_END:
                            module.add_bank("inner_g2", cfg.inner_rank, cfg.inner_alpha, cfg.inner_dropout)
        self.collect_diagnostics = False
        self.last_diagnostics, self.last_block_trace, self.last_attention_trace, self.last_cache_audit = {}, (), (), ()
        self.last_final_norm_calls = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=False, answer_prefix_length=None,
                observer=None, **kwargs):
        if self.gradient_checkpointing or past_key_values is not None or use_cache:
            raise ValueError("only internal differentiable caches; no cross-forward cache/recomputation")
        if kwargs:
            raise ValueError("unsupported hybrid argument: " + ",".join(sorted(kwargs)))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one input representation required")
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, width, _ = h.shape
        a, p = AUDIO_PREFIX, answer_prefix_length
        if (h.dtype != torch.float32 or type(p) is not int or not a < p < width or width > MAX_PADDED_TOKENS):
            raise ValueError("invalid FP32 audio/context/answer geometry")
        if (attention_mask is None or attention_mask.shape != (batch, width)
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())):
            raise ValueError("explicit binary three-segment attention mask required")
        valid = attention_mask.bool()
        if (not bool(valid[:, :a].all()) or not bool(valid[:, p-1:p+1].all())
                or bool((valid[:, a:p-1] & ~valid[:, a+1:p]).any())
                or bool((~valid[:, p:-1] & valid[:, p+1:]).any())):
            raise ValueError("audio52 fixed, nonempty context left-pad, answer right-pad required")
        expected_positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)
        if position_ids is None:
            position_ids = expected_positions
        if not torch.equal(position_ids, expected_positions):
            raise ValueError("all nested paths must reuse original real-token positions")
        physical_positions = torch.arange(width, device=h.device)
        if cache_position is not None and not torch.equal(cache_position, physical_positions):
            raise ValueError("physical positions must be contiguous")
        rope = self.rotary_emb(h, position_ids)
        masks = {start: causal_mask(attention_mask, start, width-start, h.dtype) for start in (0, a, p)}
        blocks, attentions, audits, inner_diagnostics = [], [], [], {}
        audio_kv = {}

        def attention(i, g, repeat, x, start, bank, prefix=None):
            slot = CaptureSlot(i, start, prefix)
            layer = self.layers[i]
            normalized = layer.input_layernorm(x)
            with lora_context(layer.self_attn, bank):
                out, _ = layer.self_attn(normalized, attention_mask=masks[start],
                    position_ids=position_ids[:, start:], past_key_value=slot, use_cache=True,
                    cache_position=physical_positions[start:], position_embeddings=tuple(v[:, start:] for v in rope))
            if slot.calls != 1 or slot.combined[0].shape[-2] != width:
                raise ValueError("nested cache length/update count differs")
            attentions.append((i, g, repeat))
            audits.append((i, g, repeat, start, width))
            if observer is not None:
                observer("attention", dict(layer=i, outer=g, repeat=repeat, start=start, bank=bank,
                    input=x, normalized=normalized, output=out, cache=slot))
            return out, slot

        def block(i, x, g=1, start=0):
            bank = "primary" if g == 1 else "outer_g2"
            main, main_cache = attention(i, g, 1, x, start, bank, audio_kv[i] if g == 2 else None)
            z = (x+main) * valid[:, start:, None]
            # Audio for the OUTER repeat is always first outer MAIN attention.
            if g == 1 and CORE_START <= i < CORE_END:
                audio_kv[i] = main_cache.prefix(a)
            if i in INNER_LAYERS:
                boundary = p if i in LATE_LAYERS else a
                local = boundary-start
                inner_input = z[:, local:]
                # For g2 late layers, combined is [old audio, CURRENT main Q/O].
                # Slice this composite, never outer1's complete context cache.
                inner_prefix = main_cache.prefix(boundary)
                extra, inner_cache = attention(i, g, 2, inner_input, boundary,
                                               f"inner_g{g}", inner_prefix)
                gate = self.adapters.inner_gate_logits[gate_key(i, g)].sigmoid()
                update = gate*extra
                updated = (inner_input+update) * valid[:, boundary:, None]
                z = torch.cat((z[:, :local], updated), dim=1)
                if observer is not None:
                    observer("inner", dict(layer=i, outer=g, start=start, boundary=boundary, input=inner_input,
                        output=extra, gate=gate, update=update, before_ffn=z,
                        main_cache=main_cache, inner_cache=inner_cache))
                if self.collect_diagnostics:
                    with torch.no_grad():
                        logit = self.adapters.inner_gate_logits[gate_key(i, g)]
                        inner_diagnostics[gate_key(i, g)] = dict(layer_one_based=i+1, outer=g,
                            prefix_width=boundary, gate_logit_min=float(logit.min()), gate_logit_max=float(logit.max()),
                            gate_min=float(gate.min()), gate_max=float(gate.max()), gate_mean=float(gate.mean()),
                            input_rms=masked_rms(inner_input, valid[:, boundary:]),
                            attention_rms=masked_rms(extra, valid[:, boundary:]),
                            update_rms=masked_rms(update, valid[:, boundary:]))
            with lora_context(self.layers[i].mlp, bank):
                out = z + self.layers[i].mlp(self.layers[i].post_attention_layernorm(z))
            out = out * valid[:, start:, None]
            blocks.append((i, g))
            if observer is not None:
                observer("block", dict(layer=i, outer=g, start=start, output=out))
            return out

        h = h*valid[:, :, None]
        for i in range(CORE_START):
            h = block(i, h)
        u1 = h[:, a:]
        if observer is not None:
            observer("initial_text", u1)
        for i in range(CORE_START, CORE_END):
            h = block(i, h)
        audio_exit, y1 = h[:, :a], h[:, a:]
        u2, parts = self.adapters.enter(u1, y1, return_parts=True)
        u2 = u2*valid[:, a:, None]
        if observer is not None:
            observer("outer_reentry", dict(u1=u1, y1=y1, u2=u2, parts=parts,
                                          audio_exit=audio_exit, audio_kv=audio_kv))
        text = u2
        for i in range(CORE_START, CORE_END):
            text = block(i, text, g=2, start=a)
        h = torch.cat((audio_exit, text), dim=1)
        if observer is not None:
            observer("recombined", h)
        for i in range(CORE_END, 32):
            h = block(i, h)
        h = self.norm(h)*valid[:, :, None]
        self.last_block_trace, self.last_attention_trace = tuple(blocks), tuple(attentions)
        self.last_cache_audit, self.last_final_norm_calls = tuple(audits), 1
        if self.last_block_trace != BLOCK_SCHEDULE or self.last_attention_trace != ATTENTION_SCHEDULE:
            raise ValueError("hybrid execution trajectory differs")
        self.last_diagnostics = {}
        if self.collect_diagnostics:
            with torch.no_grad():
                beta, weight = parts["beta"], self.adapters.reentry.weight
                self.last_diagnostics = dict(block_calls=43, attention_calls=69, ffn_calls=43, final_norm_calls=1,
                    outer_audio_cache_layers=len(audio_kv), audio_width=a, answer_prefix_width=p,
                    sequence_width=width, valid_text_tokens=int(valid[:, a:].sum()), inner_paths=inner_diagnostics,
                    beta_min=float(beta.min()), beta_max=float(beta.max()), beta_mean=float(beta.mean()),
                    initial_text_rms=masked_rms(u1, valid[:, a:]), first_text_rms=masked_rms(y1, valid[:, a:]),
                    outer_delta_rms=masked_rms(parts["delta"], valid[:, a:]),
                    outer_update_rms=masked_rms(parts["update"], valid[:, a:]),
                    final_text_rms=masked_rms(text, valid[:, a:]),
                    reentry_distance_from_identity=float((weight-torch.eye(weight.shape[0], device=weight.device)).norm()),
                    statistics="rank0_last_micro_valid_tokens_only", output="first_audio_exit_plus_second_text_exit")
        return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=None)


def install(lm, cfg=AdapterConfig()):
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError("refusing to reinstall/reset adapters")
    original = {id(p) for p in lm.model.parameters()}
    decoder = RecurrentDecoder(lm.model, cfg).to(device=lm.model.embed_tokens.weight.device, dtype=torch.float32)
    if not original.issubset({id(p) for p in decoder.parameters()}):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(decoder)
    return decoder
