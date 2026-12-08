"""Inference-only54-slot cache: immutable primary Prefix, independent Suffix banks."""
import importlib
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel
from . import registry


class SuffixLayer(DynamicLayer):
    """Store only this pass's Suffix history; return original Prefix + history."""
    def __init__(self):
        super().__init__()
        self.prefix = None

    def update(self, key_states, value_states, cache_kwargs=None):
        if self.prefix is None:
            raise ValueError('suffix cache requires the original pass-one Prefix')
        key, value = super().update(key_states, value_states, cache_kwargs)
        return torch.cat((self.prefix[0], key), -2), torch.cat((self.prefix[1], value), -2)

    def get_seq_length(self, cache_position=None):
        return (0 if self.prefix is None else self.prefix[0].shape[-2]) + super().get_seq_length(cache_position)


class SuffixCache(DynamicCache):
    """Per-generation split context passed through the public HF cache argument."""
    def __init__(self, prefix_length, model):
        super().__init__()
        if type(prefix_length) is not int or prefix_length <= 52 or model not in registry.MODELS:
            raise ValueError('explicit nonempty audio/question Prefix and registered model required')
        self.prefix_length, self.model = prefix_length, model
        self.layers = [DynamicLayer() for _ in range(28)] + [SuffixLayer() for _ in range(22)] + [DynamicLayer() for _ in range(4)]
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
        if len(self) != 54 or tuple(self.get_seq_length(i) for i in range(54)) != (length,)*54:
            raise ValueError('54 effective Prefix+Suffix cache lengths must equal the full sequence length')
        if length == 0:
            if self.prefixes or any(x.keys is not None or isinstance(x, SuffixLayer) and x.prefix is not None for x in self.layers):
                raise ValueError('nonempty initial cache')
            return
        if set(self.prefixes) != set(range(17, 28)):
            raise ValueError('requires eleven original primary Prefix KV pairs')
        for step in (2, 3):
            for j, physical in enumerate(range(17, 28)):
                layer = self.layers[28+(step-2)*11+j]
                if (layer.prefix is not self.prefixes[physical]
                        or layer.prefix[0].shape[-2] != self.prefix_length
                        or layer.keys.shape[-2] != length-self.prefix_length):
                    raise ValueError('loop cache Prefix provenance or Suffix length differs')


class CacheSlot:
    def __init__(self, cache, logical, physical, initial):
        self.cache, self.logical, self.physical, self.initial = cache, logical, physical, initial
        self.calls = 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError('unexpected/repeated physical KV update')
        self.calls += 1
        layer = self.cache.layers[self.logical]
        if isinstance(layer, SuffixLayer):
            original = self.cache.prefixes[self.physical]
            if layer.prefix is None:
                layer.prefix = original
            elif layer.prefix is not original:
                raise ValueError('loop Prefix must remain the original primary pair')
        result = self.cache.update(key, value, self.logical, cache_kwargs)
        if self.initial and 17 <= self.physical < 28 and self.logical < 28:
            p = self.cache.prefix_length
            if self.physical in self.cache.prefixes:
                raise ValueError('original Prefix may only be captured once')
            # Keys are already rotated by the native attention module.
            self.cache.prefixes[self.physical] = (key[:, :, :p].clone(), value[:, :, :p].clone())
        return result


def causal_mask(positions, total, dtype):
    allowed = torch.arange(total, device=positions.device)[None, :] <= positions[:, None]
    return torch.zeros((1, 1, len(positions), total), dtype=dtype, device=positions.device).masked_fill(~allowed[None, None], float('-inf'))


class CachedDecoder(LlamaModel):
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                inputs_embeds=None, cache_position=None, use_cache=None, prefix_length=None,
                num_passes=None, **kwargs):
        if (self.training or self.gradient_checkpointing or torch.is_autocast_enabled()
                or torch.is_autocast_enabled('cpu') or num_passes not in (None, 3)):
            raise ValueError('fixed T3 eval/FP32 without AMP/recomputation required')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit read-only observers')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if hidden.dtype != torch.float32 or hidden.shape[0] != 1 or hidden.shape[1] == 0:
            raise ValueError('nonempty FP32 batch1 required')
        if not (self.config.use_cache if use_cache is None else use_cache):
            raise ValueError('use the original training decoder for no-cache reference')
        if past_key_values is None and prefix_length is not None:
            past_key_values = SuffixCache(prefix_length, self._suffix_eval_model)
        cache = past_key_values
        if not isinstance(cache, SuffixCache) or cache.model != self._suffix_eval_model:
            raise ValueError('generation requires a fresh matching SuffixCache with an explicit split')
        p, seen, q = cache.prefix_length, cache.get_seq_length(), hidden.shape[1]
        cache.audit(seen)
        if prefix_length is not None and prefix_length != p:
            raise ValueError('question/options boundary changed during generation')
        initial = seen == 0
        total = seen + q
        if (initial and not 0 < p < q) or (not initial and p >= seen) or total > self.config.max_position_embeddings:
            raise ValueError('invalid split or model context length')
        if (attention_mask is None or attention_mask.shape != (1, total)
                or not bool((attention_mask == 1).all())):
            raise ValueError('native unpadded batch1 attention mask must span the entire cached sequence')
        positions = torch.arange(seen, total, device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position, positions):
            raise ValueError('physical cache positions must be contiguous')
        if position_ids is None:
            position_ids = positions[None]
        if not torch.equal(position_ids, positions[None]):
            raise ValueError('RoPE positions must keep original global token positions for all passes')
        full_mask = causal_mask(positions, total, hidden.dtype)
        rope = self.rotary_emb(hidden, position_ids)
        start = p if initial else 0
        suffix_positions = positions[start:]
        suffix_rope = tuple(x[:, start:] for x in rope)
        trace, banks, lengths = [], [], []
        training = importlib.import_module(registry.MODELS[self._suffix_eval_model]['package']+'.adapters')

        def block(x, physical, bank, suffix=False):
            logical = len(trace)
            slot = CacheSlot(cache, logical, physical, initial)
            with training.lora_context(self.layers[physical], bank):
                x = self.layers[physical](x, attention_mask=full_mask[:, :, start:] if suffix else full_mask,
                    position_ids=position_ids[:, start:] if suffix else position_ids,
                    past_key_value=slot, use_cache=True,
                    cache_position=suffix_positions if suffix else positions,
                    position_embeddings=suffix_rope if suffix else rope)
            if slot.calls != 1:
                raise ValueError('each logical KV slot must update exactly once')
            trace.append(physical)
            banks.append((physical, bank))
            lengths.append(x.shape[1])
            return x

        for i in range(17):
            hidden = block(hidden, i, 'primary')
        previous_input = hidden[:, start:]
        for i in range(17, 28):
            hidden = block(hidden, i, 'primary')
        first_prefix = hidden[:, :p] if initial else None
        first_suffix = hidden[:, start:]
        suffix = first_suffix
        for step in (2, 3):
            if registry.MODELS[self._suffix_eval_model]['delta']:
                next_input = self.adapters.enter(previous_input, suffix, step)
            else:
                next_input = self.adapters.enter(suffix, step)
            suffix = next_input
            for i in range(17, 28):
                suffix = block(suffix, i, f'loop_t{step}', suffix=True)
            previous_input = next_input
        if not bool(torch.isfinite(suffix).all()):
            raise ValueError('nonfinite third-pass Suffix state')
        combined = suffix if registry.MODELS[self._suffix_eval_model]['delta'] else self.adapters.merge(first_suffix, suffix)
        hidden = torch.cat((first_prefix, combined), 1) if initial else combined
        for i in range(28, 32):
            hidden = block(hidden, i, 'primary')
        hidden = self.norm(hidden)
        self.last_layer_trace = tuple(trace)
        self.last_lora_trace = tuple(banks)
        self.last_query_lengths = tuple(lengths)
        self.last_reentry_steps = (2, 3)
        self.last_cache_lengths = tuple(cache.get_seq_length(i) for i in range(54))
        self.last_prefix_length = p
        cache.audit(total)
        self.verify_execution(trace, [], [1])
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=cache)

    def verify_execution(self, trace, gates, norms):
        expected = tuple((i, 'primary') for i in range(28))
        expected += tuple((i, f'loop_t{step}') for step in (2, 3) for i in range(17, 28))
        expected += tuple((i, 'primary') for i in range(28, 32))
        modules = importlib.import_module(registry.MODELS[self._suffix_eval_model]['package']+'.adapters')
        if (tuple(trace) != registry.SCHEDULE or self.last_layer_trace != registry.SCHEDULE or gates or len(norms) != 1
                or self.last_lora_trace != expected or self.last_reentry_steps != (2, 3)
                or any(m.active_bank != 'primary' for m in self.modules() if isinstance(m, modules.MultiLoRALinear))):
            raise ValueError('54-block / three exclusive banks / two reentries / one final norm execution differs')


def enable(lm, model):
    training = importlib.import_module(registry.MODELS[model]['package']+'.recurrent')
    decoder = lm.model
    if type(decoder) is not training.RecurrentDecoder or len(decoder.layers) != 32:
        raise ValueError('requires the corresponding trained32-layer split decoder')
    before = {n: id(p) for n, p in lm.named_parameters()}
    decoder.__class__ = CachedDecoder
    decoder._suffix_eval_model = model
    if before != {n: id(p) for n, p in lm.named_parameters()}:
        raise ValueError('cache adaptation changed Parameter identity')
    lm.config.use_cache = True
    lm.generation_config.use_cache = True
    return decoder
