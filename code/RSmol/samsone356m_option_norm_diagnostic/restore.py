"""Strict completed-source validation followed by model-only initialization."""
import importlib
from pathlib import Path
import torch
from .protocol import EXPERIMENTS, RELEASED_SHA256, SOURCE_STEP


def restore_saved(model, saved, source_contract, source_checkpoint, build_optimizer, released_sha):
    binding = saved.get('contract', {})
    geometry = binding.get('geometry', {})
    if (binding.get('recipe') != source_contract.RECIPE
            or binding.get('initialization', {}).get('sha256') != released_sha
            or released_sha != RELEASED_SHA256
            or geometry != source_contract.geometry(geometry.get('rows', 0))
            or saved.get('total_step') != SOURCE_STEP or geometry.get('total_steps') != SOURCE_STEP
            or saved.get('cursor') != [3, 0]):
        raise ValueError('requires the exact completed step12789 original training recipe/initialization')
    if 'execution' in binding and binding['execution'] != dict(kind='formal', smoke_updates=None):
        raise ValueError('source must be completed formal training, never smoke')
    # The original validator checks schema/route/recipe, all state tensors,
    # frozen released values, tied aliases, and the source optimizer/RNG payload.
    # This temporary optimizer has NO moments; none of the saved optimizer is loaded.
    template_optimizer = build_optimizer(model, geometry)
    source_checkpoint.validate(saved, model, template_optimizer, binding, allow_complete=True)
    del template_optimizer
    model.load_state_dict(saved['state_dict'], strict=True)
    for name, value in model.state_dict().items():
        if not torch.equal(value.detach().cpu(), saved['state_dict'][name].cpu()):
            raise ValueError('source model tensor not restored exactly: ' + name)
    model.audit()
    return dict(source_step=SOURCE_STEP, source_route=saved['route'],
        source_schema=saved['schema_version'], dataset_seal=binding['dataset_seal'],
        geometry=geometry, model_only=True, optimizer_restored=False,
        scheduler_restored=False, rng_restored=False, learned_gate_restored=True)


def restore_source(model, args, key, released_audit):
    entry = EXPERIMENTS[key]
    path = Path(args.source_checkpoint)
    if path.as_posix() != entry['source_checkpoint']:
        raise ValueError('source checkpoint must be the user-pinned absolute path')
    package = entry['package']
    source_contract = importlib.import_module(package + '.source_contract')
    source_checkpoint = importlib.import_module(package + '.source_checkpoint')
    preflight = importlib.import_module(package + '.preflight')
    from mizar_s3_data_prepare.io_utils import identity
    before = path.stat()
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    result = restore_saved(model, saved, source_contract, source_checkpoint,
                           preflight.build_optimizer, released_audit['checkpoint_sha256'])
    fingerprint = identity(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('source checkpoint changed while restoring')
    if getattr(args, 'source_identity', fingerprint) != fingerprint:
        raise ValueError('source checkpoint differs from CPU admission')
    result.update(identity=fingerprint, path=str(path), experiment=key,
                  learned_gate_restored=entry['exits'] == 3)
    return result
