"""A single ordered traversal of the 32 original blocks; no KV or loop modules."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel
from .adapters import AdapterConfig, PrimaryLoRALinear, LORA_TARGETS, consume_reference_draw
from .contract import MAX_PADDED_TOKENS, SCHEDULE


def causal_mask(attention, query_start, query_length, dtype):
    """Same physical causal visibility and padding convention as comparison route."""
    width = attention.shape[1]
    keys = torch.arange(width, device=attention.device)
    queries = torch.arange(query_start, query_start + query_length, device=attention.device)
    valid = attention.bool()
    qvalid = valid[:, query_start:query_start + query_length]
    allowed = (keys[None, None, :] <= queries[None, :, None]) & valid[:, None, :]
    allowed = allowed | ((~qvalid)[:, :, None] & (keys[None, None, :] == queries[None, :, None]))
    return torch.zeros((attention.shape[0], 1, query_length, width), device=attention.device, dtype=dtype).masked_fill(~allowed[:, None], float("-inf"))


class SinglePassDecoder(LlamaModel):
    def __init__(self, native, cfg):
        if transformers_version != "4.54.1" or len(native.layers) != 32:
            raise ValueError("requires native32 Llama and transformers==4.54.1")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.adapter_config = cfg
        consume_reference_draw((self.config.hidden_size, self.config.hidden_size))
        for i, layer in enumerate(self.layers):
            for parent, name in LORA_TARGETS:
                owner = getattr(layer, parent)
                setattr(owner, name, PrimaryLoRALinear(getattr(owner, name), cfg, 17 <= i < 28))
        self.collect_diagnostics = False
        self.last_diagnostics, self.last_layer_trace, self.last_final_norm_calls = {}, (), 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=False, prefix_length=None,
                observer=None, **kwargs):
        if self.gradient_checkpointing or past_key_values is not None or use_cache:
            raise ValueError("single-pass training requires no cache or activation recomputation")
        if kwargs:
            raise ValueError("unsupported single-pass argument: " + ",".join(sorted(kwargs)))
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
        mask = causal_mask(attention_mask, 0, width, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        hidden = hidden * valid[:, :, None]
        trace = []
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, attention_mask=mask, position_ids=position_ids, past_key_value=None,
                use_cache=False, cache_position=physical_positions, position_embeddings=rope)
            hidden = hidden * valid[:, :, None]
            trace.append(i)
            if observer is not None:
                observer("block", (i, hidden))
        hidden = self.norm(hidden) * valid[:, :, None]
        self.last_layer_trace, self.last_final_norm_calls = tuple(trace), 1
        if self.last_layer_trace != SCHEDULE:
            raise ValueError("single-pass trajectory must be exactly layers0..31")
        self.last_diagnostics = {}
        if self.collect_diagnostics:
            with torch.no_grad():
                self.last_diagnostics = dict(block_calls=32, final_norm_calls=1, prefix_width=p,
                    suffix_width=width-p, valid_suffix_tokens=int(valid[:, p:].sum()),
                    final_suffix_rms=float(hidden[:, p:][valid[:, p:]].square().mean().sqrt()),
                    statistics="rank0_last_micro_valid_tokens_only", mode="single_pass")
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm, cfg=AdapterConfig()):
    if isinstance(lm.model, SinglePassDecoder):
        raise ValueError("refusing to reinstall/reset primary LoRA")
    original = {id(p) for p in lm.model.parameters()}
    decoder = SinglePassDecoder(lm.model, cfg).to(device=lm.model.embed_tokens.weight.device, dtype=torch.float32)
    if not original.issubset({id(p) for p in decoder.parameters()}):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(decoder)
    return decoder
