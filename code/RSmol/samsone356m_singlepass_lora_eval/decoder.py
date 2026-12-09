"""Enable unmodified native Llama cache while retaining every learned LoRA bank."""


def enable(lm):
    from transformers import __version__
    from transformers.models.llama.modeling_llama import LlamaModel
    from samsone356m_s2_singlepass_lora_baseline.recurrent import SinglePassDecoder
    from samsone356m_s2_singlepass_lora_baseline.adapters import PrimaryLoRALinear, LORA_TARGETS
    decoder = lm.model
    if __version__ != '4.54.1' or type(decoder) is not SinglePassDecoder or len(decoder.layers) != 32:
        raise ValueError('expected unmodified schema7 native32 training decoder and Transformers4.54.1')
    modules = [m for m in decoder.modules() if isinstance(m, PrimaryLoRALinear)]
    if len(modules) != 32*7 or any(set(m.banks) != {'primary'} for m in modules):
        raise ValueError('all32 primary-only seven-projection LoRA required')
    for index, layer in enumerate(decoder.layers):
        if layer.self_attn.layer_idx != index:
            raise ValueError('physical layer_idx changed')
        for parent, name in LORA_TARGETS:
            if not isinstance(getattr(getattr(layer, parent), name), PrimaryLoRALinear):
                raise ValueError('missing primary LoRA projection')
    before = {n:id(p) for n,p in lm.named_parameters()}
    state_keys = set(lm.state_dict())
    # Change forward behavior only. Native32 uses the same causal blocks, RoPE,
    # norm, weights and LoRA wrappers; no merge, new model or parameter copies.
    decoder.__class__ = LlamaModel
    lm.config.use_cache = True
    lm.generation_config.use_cache = True
    if before != {n:id(p) for n,p in lm.named_parameters()} or state_keys != set(lm.state_dict()):
        raise ValueError('cache adaptation changed state inventory or Parameter identity')
