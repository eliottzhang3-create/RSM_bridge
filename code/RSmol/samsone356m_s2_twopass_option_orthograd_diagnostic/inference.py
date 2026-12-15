"""Strict new-checkpoint restore; ordinary44-block T2 logits, no loss projection."""
from pathlib import Path
import torch
from . import checkpoint, contract
from .model import build
from .preflight import build_optimizer


def restore(model, saved):
    binding = saved.get('contract', {})
    if (binding.get('recipe') != contract.RECIPE
            or binding.get('geometry') != contract.geometry(binding.get('geometry', {}).get('rows', 0))
            or binding.get('execution') != dict(kind='formal', smoke_updates=None)):
        raise ValueError('inference requires this formal two-exit orthogonal-gradient contract; smoke/old routes rejected')
    optimizer = build_optimizer(model, binding['geometry'])
    checkpoint.validate(saved, model, optimizer, binding, allow_complete=True)
    model.load_state_dict(saved['state_dict'], strict=True)
    model.eval()
    model.audio_lm.text_model.model.generation_config.use_cache = False
    from .raw_generation import install
    install(model.audio_lm.text_model.model)
    model.audio_lm.requires_grad_(False)
    return model.audio_lm


def load(args, trained_checkpoint, device='cpu'):
    """args holds original released checkpoint/config paths; no dataset is read."""
    model, instance, audit = build(args, torch.device('cpu'))
    saved = torch.load(Path(trained_checkpoint), map_location='cpu', weights_only=True, mmap=True)
    if saved.get('contract', {}).get('initialization', {}).get('sha256') != audit['checkpoint_sha256']:
        raise ValueError('inference released initialization differs from training')
    restore(model, saved)
    instance.model.to(device=device, dtype=torch.float32)
    instance.device = torch.device(device)
    return instance, dict(status='RESTORED_RAW_T2', step=saved['total_step'],
        schema_version=contract.SCHEMA_VERSION, inference_rescaling=False,
        option_transform_used_in_forward=False, use_cache=False)
