"""54 independent full KV histories; causal tokenwise delta reentry, no frozen Prefix."""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel
from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0.adapters import MultiLoRALinear, LORA_TARGETS, lora_context
from . import registry


class FullSequenceCache(DynamicCache):
    def __init__(self):
        super().__init__()
        self.layers = [DynamicLayer() for _ in registry.SCHEDULE]

    def audit(self, length):
        if (len(self) != 54 or len({id(x) for x in self.layers}) != 54
                or tuple(self.get_seq_length(i) for i in range(54)) != (length,)*54):
            raise ValueError('54 independent full-history slots must have equal original sequence lengths')
        tensors = []
        for layer in self.layers:
            if length == 0:
                if layer.keys is not None or layer.values is not None:
                    raise ValueError('initial cache must be empty in every slot')
            else:
                for value in (layer.keys, layer.values):
                    if value is None or value.ndim != 4 or value.shape[0] != 1 or value.shape[-2] != length or value.dtype != torch.float32:
                        raise ValueError('invalid complete KV history shape/dtype')
                    tensors.append(value.data_ptr())
                if layer.keys.shape != layer.values.shape:
                    raise ValueError('KV geometry differs')
        if len(tensors) != len(set(tensors)):
            raise ValueError('different logical KV histories must not alias')


class CacheSlot:
    def __init__(self, cache, logical, physical):
        self.cache, self.logical, self.physical, self.calls = cache, logical, physical, 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError('wrong physical index or repeated logical KV update')
        self.calls += 1
        return self.cache.update(key, value, self.logical, cache_kwargs)


def causal_mask(positions, total, dtype):
    visible = torch.arange(total, device=positions.device)[None, :] <= positions[:, None]
    return torch.zeros((1, 1, len(positions), total), device=positions.device, dtype=dtype).masked_fill(~visible[None, None], float('-inf'))


class CachedDecoder(LlamaModel):
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, **kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):
            raise ValueError('schema9 inference requires eval/FP32 without AMP/recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use read-only execution observers')
        if set(kwargs) - {'output_attentions', 'output_hidden_states', 'return_dict'}:
            raise ValueError('unsupported full-sequence inference argument: '+','.join(sorted(kwargs)))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.dtype != torch.float32 or hidden.shape[0] != 1 or hidden.shape[1] == 0:
            raise ValueError('nonempty FP32 batch1 required')
        if not (self.config.use_cache if use_cache is None else use_cache):
            raise ValueError('use original schema9 training decoder for no-cache reference')
        cache = FullSequenceCache() if past_key_values is None else past_key_values
        if not isinstance(cache, FullSequenceCache):
            raise ValueError('full-sequence generation requires its own complete54-slot cache')
        seen, q = cache.get_seq_length(), hidden.shape[1]
        cache.audit(seen)
        total = seen + q
        if total > self.config.max_position_embeddings:
            raise ValueError('original model context exceeded; no truncation')
        if (attention_mask is None or attention_mask.shape != (1, total)
                or not bool((attention_mask == 1).all())):
            raise ValueError('native unpadded batch1 mask must cover complete KV history')
        positions = torch.arange(seen, total, device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position, positions):
            raise ValueError('cache positions must remain contiguous original positions')
        if position_ids is None:
            position_ids = positions[None]
        if not torch.equal(position_ids, positions[None]):
            raise ValueError('all three passes must use original global RoPE positions')
        mask = causal_mask(positions, total, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        trace, banks, lengths, steps = [], [], [], []

        def block(x, physical, bank):
            slot = CacheSlot(cache, len(trace), physical)
            with lora_context(self.layers[physical], bank):
                x = self.layers[physical](x, attention_mask=mask, position_ids=position_ids,
                    past_key_value=slot, use_cache=True, cache_position=positions, position_embeddings=rope)
            if slot.calls != 1:
                raise ValueError('each logical full-history KV slot must update exactly once')
            trace.append(physical); banks.append((physical, bank)); lengths.append(x.shape[1])
            return x

        for i in range(17):
            hidden = block(hidden, i, 'primary')
        previous_input = hidden
        for i in range(17, 28):
            hidden = block(hidden, i, 'primary')
        for step in (2, 3):
            next_input = self.adapters.enter(previous_input, hidden, step)
            hidden = next_input
            for i in range(17, 28):
                hidden = block(hidden, i, f'loop_t{step}')
            previous_input = next_input
            steps.append(step)
        for i in range(28, 32):
            hidden = block(hidden, i, 'primary')
        hidden = self.norm(hidden)
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError('nonfinite full-sequence decoder output')
        self.last_layer_trace, self.last_lora_trace = tuple(trace), tuple(banks)
        self.last_query_lengths, self.last_reentry_steps = tuple(lengths), tuple(steps)
        self.last_cache_lengths = tuple(cache.get_seq_length(i) for i in range(54))
        self.last_final_norm_calls = 1
        cache.audit(total)
        self.verify_execution()
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=cache)

    def verify_execution(self):
        if (self.last_layer_trace != registry.SCHEDULE or self.last_lora_trace != registry.BANK_SCHEDULE
                or self.last_reentry_steps != (2, 3) or self.last_final_norm_calls != 1
                or len(set(self.last_query_lengths)) != 1
                or any(m.active_bank != 'primary' for m in self.modules() if isinstance(m, MultiLoRALinear))):
            raise ValueError('schema9 requires54 complete blocks/three exclusive banks/two reentries/one norm')


def enable(lm):
    from transformers import __version__
    from samsone356m_s2_l18_28x3_fullseq_delta_reentry_sigmoid0.recurrent import RecurrentDecoder
    if __version__ != '4.54.1' or type(lm.model) is not RecurrentDecoder or len(lm.model.layers) != 32:
        raise ValueError('expected corresponding schema9 native32 training decoder and Transformers4.54.1')
    for i, layer in enumerate(lm.model.layers):
        wanted = {'primary', 'loop_t2', 'loop_t3'} if 17 <= i < 28 else {'primary'}
        if layer.self_attn.layer_idx != i:
            raise ValueError('physical layer_idx changed')
        for parent, name in LORA_TARGETS:
            module = getattr(getattr(layer, parent), name)
            if not isinstance(module, MultiLoRALinear) or set(module.banks) != wanted or module.active_bank != 'primary':
                raise ValueError('all32 primary and core11 independent loop_t2/t3 banks required')
    before = {n:id(p) for n,p in lm.named_parameters()}
    state = set(lm.state_dict())
    lm.model.__class__ = CachedDecoder
    lm.config.use_cache = True; lm.generation_config.use_cache = True
    if before != {n:id(p) for n,p in lm.named_parameters()} or state != set(lm.state_dict()):
        raise ValueError('cache adaptation changed state inventory or Parameter objects')
    return lm.model
