"""Copied native strict loader, additionally reject project training checkpoints."""


def load_checkpoint(model, checkpoint):
    import torch
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(payload, dict) and any(k in payload for k in
            ('route', 'contract', 'schema_version', 'optimizer_inventory', 'frozen_sha256')):
        raise ValueError('fresh phase2 must start from original released Samsone356M, not a project training checkpoint')
    state = payload.get('state_dict') if isinstance(payload, dict) else None
    if not isinstance(state, dict) or not state or not all(k.startswith('audio_lm.') for k in state):
        raise ValueError('expected complete released AudioLMExperiment audio_lm state_dict')
    state = {k.removeprefix('audio_lm.'): v for k, v in state.items()}
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError(f'checkpoint keys differ: missing={sorted(set(expected)-set(state))}, extra={sorted(set(state)-set(expected))}')
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[name].shape:
            raise ValueError('invalid checkpoint tensor/shape: ' + name)
        if value.is_floating_point() and (value.dtype not in (torch.float32, torch.bfloat16) or not bool(torch.isfinite(value).all())):
            raise ValueError('invalid checkpoint floating dtype/values: ' + name)
        if not value.is_floating_point() and value.dtype != expected[name].dtype:
            raise ValueError('checkpoint non-floating dtype differs: ' + name)
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight',
               'text_model.embedding_layer.weight')
    if not all(name in state for name in aliases) or not all(torch.equal(state[aliases[0]], state[name]) for name in aliases):
        raise ValueError('checkpoint tied embedding aliases conflict')
    model.float()
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        if not torch.equal(value, state[name].to(dtype=value.dtype)):
            raise ValueError('loaded value differs from checkpoint: ' + name)
    if model.text_model.model.get_input_embeddings().weight is not model.text_model.model.get_output_embeddings().weight:
        raise ValueError('embedding/output weights are not tied')
    return sorted({str(value.dtype) for value in state.values()})
