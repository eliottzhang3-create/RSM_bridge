"""Parameter-free native32 decoder: L1-13, shared L14-28 twice, L29-32."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel, create_causal_mask

from .contract import TRACE


class LoopDecoder(LlamaModel):
    def __init__(self, native):
        if (transformers_version != '4.54.1' or type(native) is not LlamaModel
                or len(native.layers) != 32 or native.config.num_hidden_layers != 32):
            raise ValueError('requires unadapted native32 and transformers4.54.1')
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.last_layer_trace = ()
        self.last_final_norm_calls = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, **kwargs):
        self.last_layer_trace, self.last_final_norm_calls = (), 0
        if use_cache or self.config.use_cache or past_key_values is not None or self.gradient_checkpointing:
            raise ValueError('pure-loop requires no KV cache or activation checkpointing')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit layer hooks for pure-loop diagnostics')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.dtype != torch.float32:
            raise ValueError('pure-loop requires FP32 activations')
        if (attention_mask is None or attention_mask.shape != hidden.shape[:2]
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())
                or not bool(attention_mask.bool().any(-1).all())):
            raise ValueError('explicit nonempty binary mask required')
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        if cache_position is None:
            cache_position = positions
        if not torch.equal(cache_position, positions):
            raise ValueError('full-sequence contiguous positions required')
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal = create_causal_mask(config=self.config, input_embeds=hidden, attention_mask=attention_mask,
            cache_position=cache_position, past_key_values=None, position_ids=position_ids)
        rope = self.rotary_emb(hidden, position_ids)
        valid = attention_mask[:, :, None].to(hidden.dtype)
        hidden = hidden * valid
        trace = []
        # The same physical layers and token positions are reused. In particular,
        # the first L28 output goes directly to the second L14; no memory/read,
        # detach, residual reentry, gate, additional norm or intermediate head.
        for index in TRACE:
            hidden = self.layers[index](hidden, attention_mask=causal, position_ids=position_ids,
                past_key_value=None, cache_position=cache_position, position_embeddings=rope) * valid
            trace.append(index)
        hidden = self.norm(hidden) * valid
        self.last_layer_trace, self.last_final_norm_calls = tuple(trace), 1
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)


def install(lm):
    if type(lm.model) is not LlamaModel:
        raise ValueError('refusing to replace an adapted decoder')
    original = dict(lm.model.state_dict())
    parameters = dict(lm.model.named_parameters())
    decoder = LoopDecoder(lm.model)
    current = decoder.state_dict()
    if set(current) != set(original) or any(not torch.equal(current[n], v) for n, v in original.items()):
        raise ValueError('pure-loop changed native tensor inventory or values')
    adopted = dict(decoder.named_parameters())
    if any(adopted[n] is not p for n, p in parameters.items()):
        raise ValueError('pure-loop replaced original Parameter objects')
    lm.set_decoder(decoder)
    return decoder
