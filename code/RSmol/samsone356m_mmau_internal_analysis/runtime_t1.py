"""MMAU-only T1 final loader; strict inherited state/contract checks unchanged.

The sole behavioral change is the old step3000 FILE being optional for an
additional provenance audit. No ancestor state is ever restored as the model.
"""
import copy
import importlib
from samsone356m_resume_bodylast_eval import registry
from samsone356m_resume_bodylast_eval.runtime import (
    training_modules, checkpoint_contract, restore_state, audit_architecture, native)
from . import lineage


def construct(args, device='cpu', dtype='float32'):
    import torch
    if args.model != 't1_resume3000_original':
        raise ValueError('MMAU private loader only supports exact T1 schema499')
    if dtype != 'float32':
        raise ValueError('evaluation requires FP32')
    training, _ = training_modules(args.model)
    baseline = copy.copy(args)
    baseline.checkpoint = args.initial_checkpoint
    initial = training.identity(args.initial_checkpoint)
    if initial['sha256'] != registry.PUBLISHED_SHA256:
        raise ValueError('expected original published Samsone356M reference')
    instance, audit = native.construct(baseline, device='cpu', dtype='float32')
    if training.identity(args.initial_checkpoint) != initial or audit['checkpoint_sha256'] != initial['sha256']:
        raise ValueError('published reference changed during construction')
    lm = instance.model.text_model.model
    lm.config.use_cache = False
    lm.generation_config.use_cache = False
    lm.gradient_checkpointing_disable()
    spec = registry.MODELS[args.model]
    if spec['kind']=='mesh':
        recurrent=importlib.import_module(spec['package']+'.recurrent')
        core=recurrent.install(lm)
        if spec['output_projection']:
            # Inference constructs the COMPLETE target inventory first, then
            # strictly replaces it from final4264. Never replay Stage1 training
            # transfer or reset the learned U after this full-state restoration.
            recurrent.install_output_projection(core)
    architecture=audit_architecture(lm,args.model)
    before = training.identity(args.checkpoint)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    restored = checkpoint_contract(saved, args.model)
    restored['provenance_admission']=lineage.verify_t1(args,saved,initial)
    restored.update(restore_state(instance.model, saved, args.model))
    audit_architecture(lm,args.model)
    del saved
    if training.identity(args.checkpoint) != before:
        raise ValueError('target checkpoint changed while loading/hashing')
    instance.device = torch.device(device)
    instance.dtype = torch.float32
    instance.max_new_tokens = 100
    if instance.device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('formal evaluation requires CUDA')
        torch.cuda.set_device(instance.device)
        torch.cuda.manual_seed_all(registry.EVALUATION_SEED)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype != torch.float32 for p in instance.model.parameters()):
        raise ValueError('entire inference model must be frozen/eval/FP32')
    if spec['kind']=='mesh':
        lm.model.audit_mode = False
    spec = registry.MODELS[args.model]
    audit.update(checkpoint=str(args.checkpoint), checkpoint_sha256=before['sha256'], checkpoint_bytes=before['bytes'],
                 initial_checkpoint=str(args.initial_checkpoint), initial_checkpoint_sha256=initial['sha256'],
                 s2_restore=restored, source_dtypes=['torch.float32'], state_entries=restored['state_entries'],
                 text_config=lm.config.to_dict(), physical_layers=32, logical_layers=len(spec['schedule']),
                 parameter_count=sum(p.numel() for p in instance.model.parameters()),
                 architecture=architecture,
                 implementation='mmau_schema499_final4264_strict_with_optional_source_file_audit',
                 execution=dict(model=args.model, checkpoint_step=registry.STEP, schedule=list(spec['schedule']),
                                use_cache=False, cache_slots=0, memory_slots=spec['slots'],
                                audio_encoding='one_batch_per_question', memory_reset='per_full_forward' if spec['kind']=='mesh' else 'no_memory'))
    instance._resume_bodylast_eval_model = args.model
    return instance, audit
