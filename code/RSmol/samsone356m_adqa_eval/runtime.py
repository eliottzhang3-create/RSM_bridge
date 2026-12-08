"""Dispatch unchanged native32/full32/delta54 model backends, never old benchmark runners."""
import copy
import importlib
from samsone_stage1 import common
from . import registry


def backend(model):
    return importlib.import_module(registry.MODELS[model]['backend'])


def construct(args, device='cpu', dtype='float32'):
    if dtype != 'float32':
        raise ValueError('fixed FP32 comparison')
    spec = registry.MODELS[args.model]
    forwarded = copy.copy(args)
    forwarded.model = spec['backend_model']
    before = args.checkpoint.stat()
    print(f'[adqa] strict FP32 model load: {args.model} / {args.checkpoint}', flush=True)
    instance, audit = backend(args.model).construct(forwarded, device=device, dtype=dtype)
    after = args.checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('checkpoint changed during model load/hashing')
    audit['adqa_target'] = dict(model=args.model, checkpoint=str(args.checkpoint), schema=spec['schema'],
        step=spec['step'], run=spec['run'], logical_layers=spec['logical_layers'], backend=spec['backend'])
    # Use a separate tag; preserve _s2_eval_model used inside the old runtimes.
    instance._adqa_eval_model = args.model
    return instance, audit


def audit_inputs(instance, args, catalog):
    from .data import AdmissionError
    from samsone356m_suffix_kv_eval import split
    model = args.model
    lengths, fingerprints, errors = [], [], []
    for row in catalog:
        try:
            normalized = instance._normalise_prompt(row['prompt'])+' answer: '
            ids = instance._tokenize(normalized)['input_ids'][0].cpu().tolist()
            length = 52 + len(ids)
            if not ids or 0 in ids or length+100 > instance.model.text_model.model.config.max_position_embeddings:
                raise ValueError('empty/EOS-containing prompt or prompt+100 exceeds model context; no truncation')
            if model == 'delta_reentry_sigmoid0':
                description = split.for_instance(instance, row['prompt'], row['question'])
                if ids != description['prompt_token_ids']:
                    raise ValueError('split prompt differs from public native prompt')
            lengths.append(length)
            fingerprints.append(dict(id=row['id'], prompt_normalized=normalized, prompt_token_ids=ids))
        except Exception as exc:
            errors.append(dict(line=row['row_index']+1, id=row['id'], error=str(exc)))
    if errors:
        raise AdmissionError('native_text', errors)
    return dict(status='PASS', rows=len(catalog), prompt_width_min=min(lengths), prompt_width_max=max(lengths),
                native_prompt_sha256=common.sha(fingerprints), gold_used=False, truncation=False,
                question_options_split=model == 'delta_reentry_sigmoid0')


def generate(instance, paths, prompt, *, question, observers=True, verify_cache=False):
    key = instance._adqa_eval_model
    extra = dict(question=question) if key == 'delta_reentry_sigmoid0' else {}
    # All three call the same public Samsone API/HF greedy generation used in MMAR.
    return backend(key).generate(instance, paths, prompt, observers=observers, verify_cache=verify_cache, **extra)
