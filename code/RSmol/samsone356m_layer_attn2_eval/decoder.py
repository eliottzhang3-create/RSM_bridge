"""32 primary histories +17 gated attention2 suffix histories with frozen Prefix KV."""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel
from samsone356m_s2_layer_attn2_suffix_kv_gate_m2.adapters import attention_bank, MultiLoRALinear
from . import registry


class SuffixLayer(DynamicLayer):
    def __init__(self):
        super().__init__()
        self.prefix = None

    def update(self, key, value, cache_kwargs=None):
        if self.prefix is None:
            raise ValueError('attention2 requires its own first-primary Prefix KV')
        key, value = super().update(key, value, cache_kwargs)
        return torch.cat((self.prefix[0], key), -2), torch.cat((self.prefix[1], value), -2)

    def get_seq_length(self, cache_position=None):
        return (0 if self.prefix is None else self.prefix[0].shape[-2])+super().get_seq_length(cache_position)


class AttentionCache(DynamicCache):
    def __init__(self, prefix_length):
        super().__init__()
        if type(prefix_length) is not int or prefix_length <= 52:
            raise ValueError('explicit nonempty audio/Question prefix required')
        self.prefix_length = prefix_length
        self.layers = [SuffixLayer() if bank == 'attn_t2' else DynamicLayer()
                       for _, bank in registry.ATTENTION_SCHEDULE]
        self.prefixes = {}

    def __getitem__(self, index):
        layer = self.layers[index]
        if isinstance(layer, SuffixLayer) and layer.prefix is not None and layer.keys is not None:
            return torch.cat((layer.prefix[0], layer.keys), -2), torch.cat((layer.prefix[1], layer.values), -2)
        return layer.keys, layer.values

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def audit(self, length):
        if len(self) != 49 or tuple(self.get_seq_length(i) for i in range(49)) != (length,)*49:
            raise ValueError('49 effective primary/attention2 cache lengths must equal original sequence length')
        if length == 0:
            if self.prefixes or any(layer.keys is not None for layer in self.layers):
                raise ValueError('generation must start with a fresh empty cache')
            return
        if set(self.prefixes) != set(registry.SELECTED):
            raise ValueError('17 layer-local first-primary Prefix pairs required')
        for slot, (physical, bank) in enumerate(registry.ATTENTION_SCHEDULE):
            if bank == 'attn_t2':
                layer = self.layers[slot]
                if (layer.prefix is not self.prefixes[physical]
                        or layer.prefix[0].shape[-2] != self.prefix_length
                        or layer.keys.shape[-2] != length-self.prefix_length):
                    raise ValueError('attention2 Prefix provenance or separate Suffix history differs')


class CacheSlot:
    def __init__(self, cache, logical, physical, bank, initial):
        self.cache, self.logical, self.physical, self.bank, self.initial = cache, logical, physical, bank, initial
        self.calls = 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError('wrong physical index or repeated logical KV update')
        self.calls += 1
        layer = self.cache.layers[self.logical]
        if self.bank == 'attn_t2':
            prefix = self.cache.prefixes[self.physical]
            if layer.prefix is None:
                layer.prefix = prefix
            elif layer.prefix is not prefix:
                raise ValueError('attention2 original Prefix changed')
        result = self.cache.update(key, value, self.logical, cache_kwargs)
        if self.initial and self.bank == 'primary' and self.physical in registry.SELECTED:
            if self.physical in self.cache.prefixes:
                raise ValueError('primary Prefix can only be captured once')
            p = self.cache.prefix_length
            # Native attention has already applied RoPE; never save primary Suffix.
            self.cache.prefixes[self.physical] = (key[:, :, :p].clone(), value[:, :, :p].clone())
        return result


def causal_mask(positions, total, dtype):
    visible = torch.arange(total, device=positions.device)[None, :] <= positions[:, None]
    return torch.zeros((1, 1, len(positions), total), device=positions.device, dtype=dtype).masked_fill(~visible[None, None], float('-inf'))


class CachedDecoder(LlamaModel):
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, prefix_length=None, **kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu')):
            raise ValueError('schema8 inference requires eval/FP32 without AMP/recomputation')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use read-only execution observers')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.dtype != torch.float32 or hidden.shape[0] != 1 or hidden.shape[1] == 0:
            raise ValueError('nonempty FP32 batch1 required')
        if not (self.config.use_cache if use_cache is None else use_cache):
            raise ValueError('use original LayerAttentionDecoder for no-cache reference')
        cache = past_key_values
        if cache is None and prefix_length is not None:
            cache = AttentionCache(prefix_length)
        if not isinstance(cache, AttentionCache):
            raise ValueError('fresh explicit AttentionCache required for public generation')
        p, seen, q = cache.prefix_length, cache.get_seq_length(), hidden.shape[1]
        cache.audit(seen)
        if prefix_length is not None and prefix_length != p:
            raise ValueError('Question/Options boundary changed during generation')
        initial, total = seen == 0, seen+q
        if (initial and not 0 < p < q) or (not initial and p >= seen) or total > self.config.max_position_embeddings:
            raise ValueError('invalid split or context width')
        if (attention_mask is None or attention_mask.shape != (1, total)
                or not bool((attention_mask == 1).all())):
            raise ValueError('native unpadded batch1 mask must cover complete effective KV')
        positions = torch.arange(seen, total, device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position, positions):
            raise ValueError('cache positions must remain contiguous original positions')
        if position_ids is None:
            position_ids = positions[None]
        if not torch.equal(position_ids, positions[None]):
            raise ValueError('both attentions must use the original global RoPE positions')
        mask = causal_mask(positions, total, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        start = p if initial else 0
        trace, attentions, ffn, gate_trace = [], [], [], []

        def attend(layer, x, bank, suffix=False):
            physical = layer.self_attn.layer_idx
            slot = CacheSlot(cache, len(attentions), physical, bank, initial)
            offset = start if suffix else 0
            with attention_bank(layer.self_attn, bank):
                out, _ = layer.self_attn(layer.input_layernorm(x),
                    attention_mask=mask[:, :, offset:], position_ids=position_ids[:, offset:],
                    past_key_value=slot, use_cache=True, cache_position=positions[offset:],
                    position_embeddings=tuple(v[:, offset:] for v in rope))
            if slot.calls != 1:
                raise ValueError('each logical attention slot must update exactly once')
            attentions.append((physical, bank))
            return out

        # Always keep the original attention-residual -> gated attention2 ->
        # single FFN ordering, including primary-only layers. No block repeats.
        for i, layer in enumerate(self.layers):
            first = hidden + attend(layer, hidden, 'primary')
            if i in registry.SELECTED:
                second_input = first[:, start:]
                second_attention = attend(layer, second_input, 'attn_t2', suffix=True)
                suffix = second_input + self.attention_gate_logits[str(i)].sigmoid()*second_attention
                first = torch.cat((first[:, :p], suffix), 1) if initial else suffix
                gate_trace.append(i)
            hidden = first + layer.mlp(layer.post_attention_layernorm(first))
            trace.append(i); ffn.append(i)
        hidden = self.norm(hidden)
        if not bool(torch.isfinite(hidden).all()):
            raise ValueError('nonfinite attention2 decoder output')
        self.last_layer_trace, self.last_attention_trace = tuple(trace), tuple(attentions)
        self.last_ffn_trace, self.last_gate_trace = tuple(ffn), tuple(gate_trace)
        self.last_cache_lengths = tuple(cache.get_seq_length(i) for i in range(49))
        self.last_final_norm_calls = 1
        cache.audit(total)
        self.verify_execution()
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=cache)

    def verify_execution(self):
        if (self.last_layer_trace != registry.SCHEDULE or self.last_ffn_trace != registry.SCHEDULE
                or self.last_attention_trace != registry.ATTENTION_SCHEDULE
                or self.last_gate_trace != registry.SELECTED or self.last_final_norm_calls != 1
                or any(m.active_bank != 'primary' for m in self.modules() if isinstance(m, MultiLoRALinear))):
            raise ValueError('schema8 requires49 attention/32 FFN/17 gates/one norm with exclusive banks')


def enable(lm):
    from samsone356m_s2_layer_attn2_suffix_kv_gate_m2.recurrent import LayerAttentionDecoder
    if type(lm.model) is not LayerAttentionDecoder or len(lm.model.layers) != 32:
        raise ValueError('expected corresponding schema8 training decoder')
    if set(lm.model.attention_gate_logits) != {str(i) for i in registry.SELECTED}:
        raise ValueError('expected17 learned layer-local sigmoid gate tensors')
    before = {n:id(p) for n,p in lm.named_parameters()}
    lm.model.__class__ = CachedDecoder
    lm.config.use_cache = True; lm.generation_config.use_cache = True
    if before != {n:id(p) for n,p in lm.named_parameters()}:
        raise ValueError('cache adaptation changed Parameter objects')
    return lm.model
