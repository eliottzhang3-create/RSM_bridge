"""Native32, complete-sequence T3 delta reentry; every pass recomputes all KV."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel
from .adapters import AdapterConfig, FullSequenceAdapters, MultiLoRALinear, LORA_TARGETS, lora_context
from .contract import CORE_START, CORE_END, MAX_TOKENS, SCHEDULE


def causal_mask(attention, dtype):
    """Full causal visibility; pad queries see only a dummy self key."""
    width = attention.shape[1]
    positions = torch.arange(width, device=attention.device)
    valid = attention.bool()
    allowed = ((positions[None, :] <= positions[:, None])[None]
               & valid[:, None, :] & valid[:, :, None])
    allowed |= (~valid)[:, :, None] & torch.eye(width, device=attention.device, dtype=torch.bool)[None]
    return torch.zeros((attention.shape[0], 1, width, width), device=attention.device,
                       dtype=dtype).masked_fill(~allowed[:, None], float("-inf"))


def masked_rms(x, mask):
    """Diagnostics only; no graph-attached tensors are retained on the model."""
    values = x.detach().float()[mask.bool()]
    if values.numel() == 0:
        raise ValueError("diagnostics require valid tokens")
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
        # Same construction/draw order as the suffix-only delta reference.
        self.adapters = FullSequenceAdapters(self.config.hidden_size, cfg)
        for i, layer in enumerate(self.layers):
            for parent, name in LORA_TARGETS:
                owner = getattr(layer, parent)
                setattr(owner, name, MultiLoRALinear(getattr(owner, name), cfg, CORE_START <= i < CORE_END))
        self.collect_diagnostics = False
        self.last_diagnostics, self.last_layer_trace = {}, ()
        self.last_final_norm_calls = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=False,
                num_passes=3, observer=None, **kwargs):
        if self.gradient_checkpointing or past_key_values is not None or use_cache:
            raise ValueError("full-sequence training requires no cache or activation recomputation")
        if kwargs:
            raise ValueError("unsupported full-sequence argument: " + ",".join(sorted(kwargs)))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one input representation required")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, width, _ = hidden.shape
        if hidden.dtype != torch.float32 or not 0 < width <= MAX_TOKENS or num_passes not in (1, 3):
            raise ValueError("invalid FP32 full-sequence geometry or depth")
        if (attention_mask is None or attention_mask.shape != (batch, width)
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())):
            raise ValueError("explicit binary full-sequence attention mask required")
        valid = attention_mask.bool()
        if not bool(valid[:, 0].all()) or bool((~valid[:, :-1] & valid[:, 1:]).any()):
            raise ValueError("full sequence must be nonempty and right padded only")
        expected_positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)
        if position_ids is None:
            position_ids = expected_positions
        if not torch.equal(position_ids, expected_positions):
            raise ValueError("all passes must use original full-sequence positions")
        physical_positions = torch.arange(width, device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position, physical_positions):
            raise ValueError("physical positions must be contiguous")
        mask = causal_mask(attention_mask, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        trace = []

        def block(i, x, bank):
            with lora_context(self.layers[i], bank):
                x = self.layers[i](x, attention_mask=mask, position_ids=position_ids, past_key_value=None,
                    use_cache=False, cache_position=physical_positions, position_embeddings=rope)
            x = x * valid[:, :, None]
            trace.append(i)
            if observer is not None:
                observer("block", (i, bank, x))
            return x

        hidden = hidden * valid[:, :, None]
        for i in range(CORE_START):
            hidden = block(i, hidden, "primary")
        previous_input = hidden
        if observer is not None:
            observer("initial_input", previous_input)
        for i in range(CORE_START, CORE_END):
            hidden = block(i, hidden, "primary")
        first = hidden
        if observer is not None:
            observer("first", first)
        diagnostics = {}
        if self.collect_diagnostics:
            diagnostics.update(initial_input_rms=masked_rms(previous_input, valid),
                               first_output_rms=masked_rms(first, valid))
        if num_passes == 3:
            for step in (2, 3):
                next_input, parts = self.adapters.enter(previous_input, hidden, step, return_parts=True)
                next_input = next_input * valid[:, :, None]
                if observer is not None:
                    observer("reentry", (step, previous_input, hidden, next_input, parts))
                if self.collect_diagnostics:
                    with torch.no_grad():
                        beta, logits = parts["beta"], self.adapters.beta_logits[step-2]
                        diagnostics[f"step{step}"] = dict(
                            beta_logit_min=float(logits.min()), beta_logit_max=float(logits.max()),
                            beta_min=float(beta.min()), beta_max=float(beta.max()), beta_mean=float(beta.mean()),
                            previous_input_rms=masked_rms(previous_input, valid),
                            previous_output_rms=masked_rms(hidden, valid),
                            delta_rms=masked_rms(parts["delta"], valid),
                            projected_delta_rms=masked_rms(parts["projected"], valid),
                            normalized_delta_rms=masked_rms(parts["normalized"], valid),
                            gated_update_rms=masked_rms(parts["update"], valid),
                            step_embedding_rms=float(self.adapters.step_embeddings[step-2].square().mean().sqrt()),
                            next_input_rms=masked_rms(next_input, valid))
                hidden = next_input
                for i in range(CORE_START, CORE_END):
                    hidden = block(i, hidden, f"loop_t{step}")
                previous_input = next_input
                if observer is not None:
                    observer("pass_output", (step, hidden))
        if observer is not None:
            observer("core_exit", hidden)
        for i in range(CORE_END, 32):
            hidden = block(i, hidden, "primary")
        hidden = self.norm(hidden) * valid[:, :, None]
        self.last_layer_trace, self.last_final_norm_calls = tuple(trace), 1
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
                    final_output_rms=masked_rms(hidden, valid), sequence_width=width,
                    valid_tokens=int(valid.sum()), statistics="rank0_last_micro_valid_tokens_only",
                    block_calls=len(trace), prefix_cache_layers=0, use_cache=False,
                    output="direct_third_full_sequence" if num_passes == 3 else "single_pass_control")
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
