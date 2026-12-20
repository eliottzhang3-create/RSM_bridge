"""Strict final model-only restore; no training build, optimizer or Stage1 transfer."""
import copy
import importlib
import re
from . import config as c


def modules(model):
    p = c.MODELS[model]['package']
    return importlib.import_module(p+'.contract'), importlib.import_module(p+'.model')


def checkpoint_contract(saved, model):
    training, _ = modules(model)
    spec = c.MODELS[model]
    contract = saved.get('contract', {})
    g = training.geometry(165395)
    if (saved.get('schema_version') != spec['schema'] or saved.get('route') != spec['route']
            or type(saved.get('total_step')) is not int or saved['total_step'] != c.STEP
            or saved.get('cursor') != [3, 0] or saved.get('epochs') != 3
            or saved.get('precision') != 'float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler', 'missing') is not None
            or contract.get('recipe') != training.RECIPE or contract.get('geometry') != g
            or saved.get('contract_sha256') != training.digest(contract)
            or saved.get('scheduler') != dict(completed_updates=c.STEP, next_lrs=training.lrs_at(c.STEP, g))):
        raise ValueError('expected own schema/route/final3879/cursor[3,0]/three-epoch FP32 recipe and geometry')
    for key in ('initialization', 'base_initialization'):
        v = contract.get(key, {})
        if (type(v.get('bytes')) is not int or v['bytes'] <= 0
                or not isinstance(v.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', v['sha256'])):
            raise ValueError('missing checkpoint provenance: '+key)
    if (contract['base_initialization']['sha256'] != c.PUBLISHED_SHA
            or contract['initialization']['sha256'] == c.PUBLISHED_SHA):
        raise ValueError('published base and Stage1 source provenance differ')
    return dict(status='FINAL_MODEL_CONTRACT_PASS', schema_version=spec['schema'], route=spec['route'],
        step=c.STEP, cursor=[3, 0], geometry=g, training_contract_sha256=saved['contract_sha256'],
        training_code_recorded=contract.get('code'), training_index_seal_recorded=contract.get('index_seal'),
        training_dataset_seal_recorded=contract.get('dataset_seal'),
        stage1_provenance_recorded=contract.get('source_stage1'),
        stage1_initialization_recorded=contract['initialization'],
        base_initialization_recorded=contract['base_initialization'],
        optimizer_created=False, optimizer_restored=False, scheduler_restored=False, rng_restored=False,
        stage1_checkpoint_loaded=False, training_dataset_checked=False, training_cursor_restored=False)


def restore_state(audio_lm, saved, model):
    import torch
    from samsone_stage1.runtime import tensor_fingerprint
    training, implementation = modules(model)
    state = saved.get('state_dict', {})
    if not state or any(not isinstance(n, str) or not n.startswith('audio_lm.') for n in state):
        raise ValueError('complete audio_lm model state required')
    state = {n.removeprefix('audio_lm.'): v for n, v in state.items()}
    current = audio_lm.state_dict()
    if set(state) != set(current):
        raise ValueError('complete state inventory differs')
    frozen = {}
    for n, v in state.items():
        original = current[n]
        if (not torch.is_tensor(v) or v.shape != original.shape or v.dtype != original.dtype
                or v.is_floating_point() and v.dtype != torch.float32 or not bool(torch.isfinite(v).all())):
            raise ValueError('invalid model tensor: '+n)
        if not implementation.trainable_name('audio_lm.'+n):
            if not torch.equal(v, original):
                raise ValueError('frozen published tensor differs: '+n)
            frozen['audio_lm.'+n] = tensor_fingerprint(v)
    if saved.get('frozen_sha256') != training.digest(frozen):
        raise ValueError('frozen checksum differs')
    inventory = {key: [] for key in training.PARAM_GROUPS}
    for n, p in audio_lm.named_parameters():
        full = 'audio_lm.'+n
        role = implementation.parameter_group(full)
        if role:
            inventory[role].append(dict(name=full, shape=list(p.shape), dtype=str(p.dtype)))
    if not all(inventory.values()) or saved.get('optimizer_inventory') != list(inventory.values()):
        raise ValueError('named training inventory differs')
    aliases = ['text_model.'+n for n in ('model.model.embed_tokens.weight', 'model.lm_head.weight', 'embedding_layer.weight')]
    if not all(torch.equal(state[aliases[0]], state[n]) for n in aliases):
        raise ValueError('tied embedding aliases disagree')
    audio_lm.load_state_dict(state, strict=True)
    if any(not torch.equal(v, state[n]) for n, v in audio_lm.state_dict().items()):
        raise ValueError('loaded values differ from final checkpoint')
    lm = audio_lm.text_model.model
    if not audio_lm.text_model.embedding_layer.weight is lm.lm_head.weight is lm.get_input_embeddings().weight:
        raise ValueError('native embedding tie lost')
    return dict(strict_load=True, loaded_values_exact=True, state_entries=len(state),
        frozen_reference_equal=True, frozen_sha256=saved['frozen_sha256'], tied_weights=True,
        named_inventory_verified=True, named_groups=len(inventory), learned_gate_loaded=model == 'token_gate')


def construct(args, device='cpu'):
    from samsone_stage1 import common
    common.offline()
    import torch
    import transformers
    if transformers.__version__ != '4.54.1':
        raise RuntimeError('requires transformers==4.54.1')
    if device != 'cpu' and not torch.cuda.is_available():
        raise RuntimeError('formal generation requires scheduled CUDA')
    base = c.identity(args.base_checkpoint)
    if base['sha256'] != c.PUBLISHED_SHA:
        raise ValueError('published Samsone356M reference SHA differs')
    native = importlib.import_module(c.MODELS[args.model]['package']+'.initialization')
    original = copy.copy(args); original.checkpoint = args.base_checkpoint
    # The existing constructor also records these in its JSON audit.
    original.text_model_dir = str(args.text_model_dir)
    original.whisper_dir = str(args.whisper_dir)
    instance, audit = native.construct(original, device='cpu', dtype='float32')
    if c.identity(args.base_checkpoint) != base or audit['checkpoint_sha256'] != base['sha256']:
        raise ValueError('base changed during construction')
    lm = instance.model.text_model.model
    lm.config.use_cache = False; lm.generation_config.use_cache = False
    lm.gradient_checkpointing_disable()
    if args.model == 'token_gate':
        from samsone356m_speech_stage2_l14_28x2_token_gate.recurrent import install
        install(lm)
    before = c.identity(args.checkpoint)
    # mmap avoids copying unused Adam payloads, but torch.load still parses the
    # complete checkpoint and SHA hashing still reads the complete file.
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model)
    if saved['contract']['base_initialization'] != base:
        raise ValueError('supplied release differs from recorded base')
    restored.update(restore_state(instance.model, saved, args.model))
    del saved
    if c.identity(args.checkpoint) != before:
        raise ValueError('checkpoint changed while loading')
    instance.device = torch.device(device); instance.dtype = torch.float32
    instance.max_new_tokens = c.PROTOCOL['max_new_tokens']
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('all model parameters must be eval/frozen/FP32')
    instance._sdeval_model = args.model
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=before['sha256'], checkpoint_bytes=before['bytes'],
        base_checkpoint_sha256=base['sha256'], final_restore=restored, text_config=lm.config.to_dict(),
        logical_layers=len(c.MODELS[args.model]['schedule']), use_cache=False, max_new_tokens=instance.max_new_tokens)
    return instance, audit


def state_fingerprint(instance):
    from samsone_stage1.runtime import tensor_fingerprint
    return c.sha({n: tensor_fingerprint(v) for n, v in instance.model.state_dict().items()})
