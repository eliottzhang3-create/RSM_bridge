"""One native HF Qwen3 traversal; only original projections gain primary LoRA."""
import torch
from transformers import __version__ as transformers_version
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model, Qwen3PreTrainedModel
from .adapters import AdapterConfig, PrimaryLoRALinear, LORA_TARGETS
from .contract import SCHEDULE


class SinglePassDecoder(Qwen3Model):
    def __init__(self, native, cfg):
        if transformers_version != '4.57.6' or len(native.layers) != 28:
            raise ValueError('requires Eureka Qwen3-28 with transformers==4.57.6')
        if any(kind != 'full_attention' for kind in native.config.layer_types):
            raise ValueError('all original Eureka blocks must use full attention')
        Qwen3PreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.has_sliding_layers = False
        self.gradient_checkpointing = False
        self.config.use_cache = False
        self.adapter_config = cfg
        for layer in self.layers:
            for parent, name in LORA_TARGETS:
                owner = getattr(layer, parent)
                setattr(owner, name, PrimaryLoRALinear(getattr(owner, name), cfg))
        self.collect_diagnostics = False
        self.last_layer_trace, self.last_diagnostics = (), {}
        self.last_final_norm_calls = 0

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=False, **kwargs):
        if self.gradient_checkpointing or self.config.use_cache or use_cache or past_key_values is not None:
            raise ValueError('single-pass training forbids KV cache and activation checkpointing')
        if kwargs:
            raise ValueError('unsupported single-pass argument: ' + ','.join(sorted(kwargs)))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('exactly one input representation is required')
        shape = input_ids.shape if input_ids is not None else inputs_embeds.shape[:2]
        if (attention_mask is None or attention_mask.ndim != 2 or attention_mask.shape != shape
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())):
            raise ValueError('explicit binary native 2D attention mask required')
        positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)
        if position_ids is not None and not torch.equal(position_ids, positions):
            raise ValueError('native position IDs must count only valid tokens')
        physical = torch.arange(shape[1], device=attention_mask.device)
        if cache_position is not None and not torch.equal(cache_position, physical):
            raise ValueError('native physical positions must be contiguous')
        trace, norm_calls = [], []
        handles = [b.register_forward_pre_hook(lambda m, a, i=i: trace.append(i))
                   for i, b in enumerate(self.layers)]
        handles.append(self.norm.register_forward_pre_hook(lambda m, a: norm_calls.append(1)))
        self.last_layer_trace, self.last_diagnostics, self.last_final_norm_calls = (), {}, 0
        try:
            # HF owns all block math, SDPA mask selection, Q/K norm and RoPE.
            # There is deliberately no no_grad/detach section in the decoder.
            result = Qwen3Model.forward(self, input_ids=input_ids, inputs_embeds=inputs_embeds,
                attention_mask=attention_mask, position_ids=positions, cache_position=physical, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if tuple(trace) != SCHEDULE or len(norm_calls) != 1 or result.past_key_values is not None:
            raise ValueError('expected layers0..27 exactly once, final norm once and no cache')
        self.last_layer_trace, self.last_final_norm_calls = tuple(trace), 1
        if self.collect_diagnostics:
            with torch.no_grad():
                valid = result.last_hidden_state[attention_mask.bool()].detach().float()
                self.last_diagnostics = dict(block_calls=28, final_norm_calls=1,
                    valid_tokens=int(attention_mask.sum()), final_valid_rms=float(valid.square().mean().sqrt()),
                    statistics='rank0_last_micro_valid_tokens_only', mode='single_pass')
        return result


def install(lm, cfg=AdapterConfig()):
    if isinstance(lm.model, SinglePassDecoder) or any(isinstance(m, PrimaryLoRALinear) for m in lm.modules()):
        raise ValueError('refusing to reset/reinstall LoRA')
    original = {id(p) for p in lm.model.parameters()}
    decoder = SinglePassDecoder(lm.model, cfg)
    if not original.issubset({id(p) for p in decoder.parameters()}):
        raise ValueError('original Parameter objects replaced')
    lm.model = decoder
    return decoder
