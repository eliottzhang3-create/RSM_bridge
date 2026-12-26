"""Read-only model-specific214 provenance, without optimizer or RNG restoration."""
import hashlib
import importlib
from pathlib import Path
from samsone_stage1 import common
from samsone_stage1.runtime import tensor_fingerprint
from . import registry


def state_digest(state):
    import torch
    return common.sha({n: dict(shape=list(v.shape), dtype=str(v.dtype), sha256=hashlib.sha256(
        v.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()) for n, v in state.items()})


def compare_state(saved, target, model, removed=()):
    import torch
    state, final = saved.get('state_dict'), target.get('state_dict')
    if not isinstance(state, dict) or not isinstance(final, dict) or set(state) != set(final)-set(removed):
        raise ValueError('source complete model state inventory differs')
    implementation = importlib.import_module(registry.MODELS[model]['package']+'.model')
    frozen = {}
    for n, v in state.items():
        t = final[n]
        if (not torch.is_tensor(v) or not torch.is_tensor(t) or v.shape != t.shape or v.dtype != t.dtype
                or v.is_floating_point() and v.dtype != torch.float32 or not bool(torch.isfinite(v).all())):
            raise ValueError('source tensor shape/FP32/finite differs: '+n)
        if not implementation.trainable_name(n):
            if not torch.equal(v, t): raise ValueError('source/target frozen tensor differs: '+n)
            frozen[n] = tensor_fingerprint(v)
    aliases = ['audio_lm.text_model.'+n for n in ('model.model.embed_tokens.weight', 'model.lm_head.weight', 'embedding_layer.weight')]
    if (not all(torch.equal(state[aliases[0]], state[n]) for n in aliases)
            or common.sha(frozen) != saved.get('frozen_sha256') or saved.get('frozen_sha256') != target.get('frozen_sha256')):
        raise ValueError('source tied aliases/frozen digest differs')
    return state


def verify(args, target):
    return preparation(args, target) if args.model == registry.L5 else original504(args, target)


def preparation(args, target):
    import torch
    c = target['contract']; receipt = target['preparation_receipt']; registry.validate_receipt(receipt)
    training = importlib.import_module(registry.MODELS[args.model]['package']+'.contract')
    # Recorded path remains tied to the exact target outer run. An explicit
    # override may point to a byte-identical copy, without rewriting history.
    expected = Path(registry.preparation(args.model)).as_posix()
    if Path(receipt['checkpoint']).as_posix() != expected: raise ValueError('receipt belongs to a different preparation run')
    before = training.identity(args.preparation_checkpoint)
    if before != receipt['checkpoint_identity']: raise ValueError('own preparation bytes/SHA differs from receipt')
    s = torch.load(args.preparation_checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if (s.get('schema_version') != target['schema_version'] or s.get('route') != target['route'] or s.get('stage') != target['stage']
            or s.get('contract') != c or s.get('contract_sha256') != training.digest(c)
            or s.get('total_step') != 214 or s.get('progress') != dict(training_stage='prepare', stage_step=214, physical_updates=214)
            or s.get('preparation_receipt') is not None or s.get('cursor') != [0, 214] or s.get('epochs') != 2 or s.get('text_epochs') != [1, 2]
            or s.get('precision') != 'float32' or s.get('autocast') is not False or s.get('grad_scaler', 'missing') is not None
            or s.get('scheduler') != dict(completed_updates=214, next_lrs=training.lrs_at(214, c['geometry']))
            or s.get('optimizer_inventory') != target.get('optimizer_inventory') or 'training_phase' in s):
        raise ValueError('own preparation214 producer/contract/progress/scheduler differs')
    state = compare_state(s, target, args.model)
    if state_digest(state) != receipt['model_sha256']: raise ValueError('own214 model continuity digest differs')
    del s
    if training.identity(args.preparation_checkpoint) != before: raise ValueError('preparation changed during read-only admission')
    return dict(status='PASS', kind='own_preparation214', source_identity=before, source_model_sha256=receipt['model_sha256'],
                source_dataset_seal=c['dataset_seal'], source_training_state_restored=False)


def original504(args, target):
    import torch
    spec, c = registry.SOURCE, target['contract']
    training = importlib.import_module(registry.MODELS[args.model]['package']+'.contract')
    if training.SOURCE_CONTRACT != spec or c['recipe']['source_model_contract_sha256'] != common.sha(spec):
        raise ValueError('revised T3 original504 source snapshot differs')
    before = training.identity(args.initial_checkpoint)
    if before != c['initialization']: raise ValueError('original504 bytes/SHA differs from target initialization')
    s = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=True, mmap=True)
    b = s.get('contract', {}); ancestor = b.get('initialization')
    if (s.get('schema_version') != 504 or s.get('route') != spec['route'] or s.get('stage') != spec['stage']
            or s.get('total_step') != 214 or b.get('recipe') != spec['recipe'] or b.get('code') != spec['code']
            or s.get('contract_sha256') != common.sha(b) or b.get('geometry') != spec['geometry']
            or s.get('cursor') != spec['cursor'] or s.get('training_phase') != spec['training_phase']
            or s.get('scheduler') != spec['scheduler'] or s.get('epochs') != 4 or s.get('text_epochs') != [1, 2, 3, 4]
            or s.get('precision') != 'float32' or s.get('autocast') is not False or s.get('grad_scaler', 'missing') is not None
            or not registry.stamp(ancestor) or ancestor['sha256'] != registry.PUBLISHED_SHA256
            or b.get('context_limit') != 8192 or b.get('dataset_seal') != c['dataset_seal']):
        raise ValueError('exact original504 step214 recipe/code/phase/ancestor/dataset required; reject505 and old T3')
    new = {'audio_lm.text_model.model.model.repool.'+n for n in ('fusion_scale', 'window_gate_scale', 'window_gate_bias')}
    new.update(n for n in target['state_dict'] if n.endswith(('.lora_A', '.lora_B')))
    state = compare_state(s, target, args.model, new)
    # Derive source11-group inventory from target named inventory, excluding
    # precisely the new12 V2-A parameters and210 LoRA tensors.
    inventory = [[p for p in group if p['name'] not in new] for group in target['optimizer_inventory'][:-1]]
    if s.get('optimizer_inventory') != inventory: raise ValueError('original504 eleven named groups differ')
    if len(new) != 213 or len(state)+213 != len(target['state_dict']): raise ValueError('exact V2-A12 plus LoRA210 extension required')
    del s
    if training.identity(args.initial_checkpoint) != before: raise ValueError('original504 changed during admission')
    return dict(status='PASS', kind='original504_step214', source_schema=504, source_step=214, source_route=spec['route'],
        source_code=spec['code'], source_identity=before, source_contract_snapshot_sha256=common.sha(spec),
        source_dataset_seal=b['dataset_seal'], published_ancestor_sha256=ancestor['sha256'], source_training_state_restored=False)
