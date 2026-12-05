"""Strict native32 model restoration and reversible, audited block substitutions."""
import copy
from contextlib import contextmanager
from samsone_stage1 import common
from samsone_stage1.runtime import tensor_fingerprint
from samsone356m_eval import runtime as native
from samsone356m_s2_eval.runtime import checkpoint_contract, restore_state
from . import config


def block_index(name):
    if not name.startswith(config.BLOCK_PREFIX):
        return None
    part = name[len(config.BLOCK_PREFIX):].split('.', 1)[0]
    index = int(part)
    if not 0 <= index < config.LAYERS:
        raise ValueError('unexpected decoder block: '+name)
    return index


def snapshot_blocks(model):
    return {n: v.detach().cpu().clone() for n, v in model.state_dict().items() if block_index(n) is not None}


class LayerBank:
    def __init__(self, model, donor):
        import torch
        decoder = model.text_model.model.model
        from transformers.models.llama.modeling_llama import LlamaModel
        if type(decoder) is not LlamaModel or len(decoder.layers) != 32:
            raise ValueError('only the single-pass native32 full model is supported')
        self.model = model
        self.donor = {n: v.detach().cpu().clone() for n, v in donor.items()}
        self.trained = snapshot_blocks(model)
        if set(self.trained) != set(self.donor) or {block_index(n) for n in donor} != set(range(32)):
            raise ValueError('donor must cover every state entry of all32 blocks')
        for name, value in self.donor.items():
            expected = self.trained[name]
            if (value.shape != expected.shape or value.dtype != expected.dtype or
                    value.dtype != torch.float32 or not bool(torch.isfinite(value).all())):
                raise ValueError('invalid donor block tensor: '+name)
        self.protected = {n: tensor_fingerprint(v) for n, v in model.state_dict().items() if block_index(n) is None}
        self.parameter_ids = {n: id(p) for n, p in model.named_parameters()}
        self.audit = dict(donor_blocks_sha256=common.sha({n: tensor_fingerprint(v) for n,v in self.donor.items()}),
                          trained_blocks_sha256=common.sha({n: tensor_fingerprint(v) for n,v in self.trained.items()}),
                          protected_sha256=common.sha(self.protected), physical_layers=32,
                          block_state_entries=len(self.trained), baseline_verified=True)
        self.validate([])

    def validate(self, layers):
        import torch
        selected = {i-1 for i in layers}
        if {n: id(p) for n,p in self.model.named_parameters()} != self.parameter_ids:
            raise ValueError('substitution replaced Parameter objects')
        for name, value in self.model.state_dict().items():
            i = block_index(name)
            if i is None:
                if name not in self.protected or tensor_fingerprint(value) != self.protected[name]:
                    raise ValueError('nonblock state changed: '+name)
            elif not torch.equal(value.detach().cpu(), (self.donor if i in selected else self.trained)[name]):
                raise ValueError('block state differs from requested condition: '+name)
        if self.model.text_model.embedding_layer.weight is not self.model.text_model.model.lm_head.weight:
            raise ValueError('embedding/head tie lost')

    def copy(self, bank, layers):
        import torch
        selected = {i-1 for i in layers}
        with torch.no_grad():
            for name, value in self.model.state_dict().items():
                if block_index(name) in selected:
                    value.copy_(bank[name].to(device=value.device))

    @contextmanager
    def condition(self, condition):
        layers = condition['layers']
        valid = [c for target in ('4','8') for c in config.conditions(target)]
        if condition not in valid:
            raise ValueError('unregistered window')
        self.validate([])
        try:
            self.copy(self.donor, layers)
            self.validate(layers)
            yield dict(self.audit, condition=condition, selected_equal_donor=True,
                       unselected_equal_trained=True, protected_unchanged=True)
        finally:
            self.copy(self.trained, layers)
            self.validate([])


def construct(a, device='cpu'):
    import torch
    initial = copy.copy(a)
    initial.checkpoint = a.initial_checkpoint
    instance, audit = native.construct(initial, device='cpu', dtype='float32')
    # Clone BEFORE restore_state copies trained values into the original Parameters.
    donor = snapshot_blocks(instance.model)
    before = a.checkpoint.stat()
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, 'full')
    if saved['contract'].get('initialization', {}).get('sha256') != audit['checkpoint_sha256']:
        raise ValueError('trained checkpoint initialization differs from the released donor')
    restored.update(restore_state(instance.model, saved, 'full'))
    del saved
    trained_sha = common.file_sha(a.checkpoint)
    after = a.checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('trained checkpoint changed during load')
    instance.device, instance.dtype = torch.device(device), torch.float32
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('allocated CUDA device required')
        torch.cuda.set_device(instance.device)
        torch.cuda.manual_seed_all(1234)
    instance.model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    lm = instance.model.text_model.model
    lm.config.use_cache = lm.generation_config.use_cache = True
    bank = LayerBank(instance.model, donor)
    audit.update(checkpoint=str(a.checkpoint), checkpoint_sha256=trained_sha,
                 initial_checkpoint=str(a.initial_checkpoint), initial_checkpoint_sha256=audit['checkpoint_sha256'],
                 s2_restore=restored, layer_bank=bank.audit, physical_layers=32, logical_layers=32, cache_slots=32)
    return instance, audit, bank


generate = native.generate
