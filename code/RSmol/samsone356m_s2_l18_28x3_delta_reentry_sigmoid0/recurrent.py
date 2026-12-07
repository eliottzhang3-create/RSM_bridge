"""Native32 with attached prefix KV and gated, normalized per-pass delta reentry."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel
from .adapters import AdapterConfig, SuffixAdapters, MultiLoRALinear, LORA_TARGETS, lora_context
from .contract import CORE_START, CORE_END, MAX_PADDED_TOKENS, SCHEDULE


class PrefixSlot:
    """One attention update per physical layer and pass; no mutable shared cache.

    Keys arrive after native RoPE. clone preserves autograd while preventing a
    sliced prefix from sharing storage with mutable full-sequence cache state.
    Prefix tensors themselves are read-only across later passes.
    """
    def __init__(self, physical, prefix_length, prefix=None):
        self.physical, self.prefix_length = physical, prefix_length
        self.prefix, self.calls, self.output_length = prefix, 0, None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError("unexpected physical cache update or reused cache container")
        self.calls += 1
        if self.prefix is None:
            self.prefix = (key[:, :, :self.prefix_length].clone(), value[:, :, :self.prefix_length].clone())
            combined = (key, value)
        else:
            pk, pv = self.prefix
            if pk.shape[-2] != self.prefix_length or pv.shape != pk.shape:
                raise ValueError("only the original prefix KV may seed a suffix pass")
            combined = (torch.cat((pk, key), dim=-2), torch.cat((pv, value), dim=-2))
        self.output_length = combined[0].shape[-2]
        return combined


def causal_mask(attention, query_start, query_length, dtype):
    """Explicit physical causal visibility plus padding; padded queries are inert.

    A padded query attends only its own dummy key to avoid all-masked softmax
    rows. Its output is zeroed after every block; valid queries never see pads.
    """
    width = attention.shape[1]
    keys = torch.arange(width, device=attention.device)
    queries = torch.arange(query_start, query_start + query_length, device=attention.device)
    valid = attention.bool()
    qvalid = valid[:, query_start:query_start + query_length]
    allowed = (keys[None, None, :] <= queries[None, :, None]) & valid[:, None, :]
    allowed = allowed | ((~qvalid)[:, :, None] & (keys[None, None, :] == queries[None, :, None]))
    return torch.zeros((attention.shape[0], 1, query_length, width), device=attention.device, dtype=dtype).masked_fill(~allowed[:, None], float("-inf"))


def masked_rms(x, mask):
    """Diagnostics only: exclude padded tokens from the scalar RMS."""
    values = x.detach().float()[mask.bool()]
    if values.numel() == 0:
        raise ValueError("diagnostics require at least one valid token")
    return float(values.square().mean().sqrt())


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
        self.adapters = SuffixAdapters(self.config.hidden_size, cfg)
        for i, layer in enumerate(self.layers):
            for parent, name in LORA_TARGETS:
                owner = getattr(layer, parent)
                setattr(owner, name, MultiLoRALinear(getattr(owner, name), cfg, CORE_START <= i < CORE_END))
        self.collect_diagnostics = False
        self.last_diagnostics, self.last_layer_trace, self.last_cache_audit = {}, (), ()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=False, prefix_length=None,
                num_passes=3, observer=None, **kwargs):
        if self.gradient_checkpointing or past_key_values is not None or use_cache:
            raise ValueError("only internal differentiable prefix caches; no cross-forward cache/recomputation")
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one input representation required")
        if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
            raise ValueError("use an explicit observer")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, width, _ = hidden.shape
        if (hidden.dtype != torch.float32 or type(prefix_length) is not int or not 0 < prefix_length < width
                or width > MAX_PADDED_TOKENS or num_passes not in (1, 3)):
            raise ValueError("invalid FP32 split geometry or depth")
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
        if cache_position is not None and not torch.equal(cache_position, torch.arange(width, device=hidden.device)):
            raise ValueError("physical cache positions must be contiguous")
        fullmask = causal_mask(attention_mask, 0, width, hidden.dtype)
        suffixmask = causal_mask(attention_mask, p, width-p, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        suffixrope = tuple(x[:, p:] for x in rope)
        trace, cache_audit, prefixes = [], [], []

        def block(i, x, bank, start=0, cache=None):
            length = x.shape[1]
            with lora_context(self.layers[i], bank):
                x = self.layers[i](x, attention_mask=fullmask if start == 0 else suffixmask,
                    position_ids=position_ids if start == 0 else position_ids[:, p:], past_key_value=cache,
                    use_cache=cache is not None, cache_position=torch.arange(start, start+length, device=x.device),
                    position_embeddings=rope if start == 0 else suffixrope)
            x = x * valid[:, start:start+length, None]
            trace.append(i)
            if cache is not None:
                if cache.calls != 1 or cache.output_length != width:
                    raise ValueError("KV length/update count differs from split contract")
                cache_audit.append((i, bank, p, cache.output_length))
            if observer is not None:
                observer("block", (i, bank, start, x))
            return x

        hidden = hidden * valid[:, :, None]
        for i in range(CORE_START):
            hidden = block(i, hidden, "primary")
        # U1 is the suffix INPUT to the first core pass, not its output S1.
        previous_input = hidden[:, p:]
        if observer is not None:
            observer("initial_suffix_input", previous_input)
        for i in range(CORE_START, CORE_END):
            slot = PrefixSlot(i, p)
            hidden = block(i, hidden, "primary", cache=slot)
            prefixes.append(slot.prefix)
        first_prefix, first_suffix = hidden[:, :p], hidden[:, p:]
        if observer is not None:
            observer("prefixes", prefixes)
            observer("first", (first_prefix, first_suffix))
        suffix = first_suffix
        diagnostics = {}
        suffix_valid = valid[:, p:]
        if self.collect_diagnostics:
            diagnostics.update(initial_input_rms=masked_rms(previous_input, suffix_valid),
                               first_suffix_rms=masked_rms(first_suffix, suffix_valid))
        if num_passes == 3:
            for step in (2, 3):
                # Retain both the previous U and S. The residual is accumulated
                # onto U; RMSNorm follows the shared projection of (S-U).
                next_input, parts = self.adapters.enter(previous_input, suffix, step, return_parts=True)
                next_input = next_input * suffix_valid[:, :, None]
                if observer is not None:
                    observer("reentry", (step, previous_input, suffix, next_input, parts))
                if self.collect_diagnostics:
                    with torch.no_grad():
                        beta = parts["beta"]
                        logits = self.adapters.beta_logits[step - 2]
                        diagnostics[f"step{step}"] = dict(
                            beta_logit_min=float(logits.min()), beta_logit_max=float(logits.max()),
                            beta_min=float(beta.min()), beta_max=float(beta.max()), beta_mean=float(beta.mean()),
                            previous_input_rms=masked_rms(previous_input, suffix_valid),
                            previous_output_rms=masked_rms(suffix, suffix_valid),
                            delta_rms=masked_rms(parts["delta"], suffix_valid),
                            projected_delta_rms=masked_rms(parts["projected"], suffix_valid),
                            normalized_delta_rms=masked_rms(parts["normalized"], suffix_valid),
                            gated_update_rms=masked_rms(parts["update"], suffix_valid),
                            step_embedding_rms=float(self.adapters.step_embeddings[step-2].square().mean().sqrt()),
                            next_input_rms=masked_rms(next_input, suffix_valid))
                suffix = next_input
                # Each step gets 11 fresh containers, sharing only immutable,
                # graph-attached original prefix tensors. Never seed from t2.
                caches = [PrefixSlot(i, p, kv) for i, kv in zip(range(CORE_START, CORE_END), prefixes)]
                for i, slot in zip(range(CORE_START, CORE_END), caches):
                    suffix = block(i, suffix, f"loop_t{step}", p, slot)
                previous_input = next_input
                if observer is not None:
                    observer("suffix", (step, suffix, caches))
            if not bool(torch.isfinite(suffix).all()):
                raise ValueError("nonfinite third-pass suffix state")
        hidden = torch.cat((first_prefix, suffix), dim=1)
        if observer is not None:
            observer("recombined", hidden)
        for i in range(CORE_END, 32):
            hidden = block(i, hidden, "primary")
        hidden = self.norm(hidden) * valid[:, :, None]
        self.last_layer_trace, self.last_cache_audit = tuple(trace), tuple(cache_audit)
        expected = SCHEDULE if num_passes == 3 else tuple(range(32))
        if self.last_layer_trace != expected:
            raise ValueError("physical execution trajectory differs")
        self.last_diagnostics = {}
        if self.collect_diagnostics:
            with torch.no_grad():
                weight = self.adapters.reentry.weight
                identity = torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype)
                self.last_diagnostics = dict(diagnostics, reentry_l2=float(weight.norm()),
                    reentry_distance_from_identity=float((weight-identity).norm()),
                    final_suffix_rms=masked_rms(suffix, suffix_valid), prefix_width=p,
                    suffix_width=width-p, valid_suffix_tokens=int(suffix_valid.sum()),
                    statistics="rank0_last_micro_valid_tokens_only", block_calls=len(trace),
                    prefix_cache_layers=len(prefixes), output="direct_third_suffix")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm, cfg=AdapterConfig()):
    if isinstance(lm.model, RecurrentDecoder):
        raise ValueError("refusing to reinstall/reset adapters")
    original = {id(p) for p in lm.model.parameters()}
    recurrent = RecurrentDecoder(lm.model, cfg).to(device=lm.model.embed_tokens.weight.device, dtype=torch.float32)
    if not original.issubset({id(p) for p in recurrent.parameters()}):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(recurrent)
    return recurrent
