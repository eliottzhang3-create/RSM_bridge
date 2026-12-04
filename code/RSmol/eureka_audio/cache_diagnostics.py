"""Separate BF16 numerical parity from cache correctness with FP32 evidence."""
import contextlib
import traceback

POLICY = 'native_bf16_structure_top1_prefill_with_strict_fp32_math_on_logit_drift_v2'


class CacheReferenceError(ValueError):
    def __init__(self, report):
        self.report = report
        first = next((c for c in report.get('checks', []) if not c['passed']), None)
        super().__init__(f'cached/full multimodal reference failed: {first}; '
                         f'diagnosis={report.get("diagnosis", "UNRESOLVED")}')


def metrics(cached, full, atol, rtol):
    import torch
    a, b = cached.detach().float(), full.detach().float()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return dict(finite=False, allclose=False, argmax_equal=False)
    close = torch.allclose(a, b, atol=atol, rtol=rtol)
    same_top = torch.equal(a.argmax(-1), b.argmax(-1))
    a, b = a.cpu(), b.cpu()
    diff = (a-b).abs()
    allowance = atol + rtol*b.abs()
    logp, logq = a.log_softmax(-1), b.log_softmax(-1)
    def leaders(value):
        values, ids = value[0].topk(min(5, value.shape[-1]))
        return dict(argmax_id=int(value[0].argmax()), top_ids=ids.tolist(),
                    top_logits=values.tolist(), top1_top2_margin=float(values[0]-values[1]))
    return dict(finite=True, allclose=close, argmax_equal=same_top, atol=atol, rtol=rtol,
                max_abs_error=float(diff.max()), mean_abs_error=float(diff.mean()),
                rms_error=float(diff.square().mean().sqrt()),
                abs_error_quantiles=dict(zip(('p50', 'p95', 'p99'),
                    torch.quantile(diff.flatten(), torch.tensor([.5, .95, .99])).tolist())),
                violation_count=int((diff > allowance).sum()), compared_logits=diff.numel(),
                kl_cached_to_full=float((logp.exp()*(logp-logq)).sum(-1).mean()),
                cached=leaders(a), full=leaders(b))


def run_reference(backbone, prefix, *, atol, rtol, first_logits=None,
                  fixed_continuation=None, call=None):
    """Use identical teacher-forced tokens and record actual RoPE positions/masks."""
    import torch
    call = call or backbone
    seq = prefix.detach().clone()
    past, checks, continuation, trace = None, [], [], []
    role = None
    position_records = []
    def rotary_before(_module, args, kwargs):
        positions = args[1] if len(args) > 1 else kwargs['position_ids']
        position_records.append(dict(call=role, position_ids=positions.detach().cpu().tolist()))
    def attention_before(module, args, kwargs):
        hidden = kwargs['hidden_states'] if 'hidden_states' in kwargs else args[0]
        mask = kwargs.get('attention_mask')
        trace.append(dict(call=role, query_tokens=hidden.shape[1],
                          mask_shape=list(mask.shape) if mask is not None else None,
                          mask_dtype=str(mask.dtype) if mask is not None else None,
                          effective_is_causal=bool(hidden.shape[1] > 1 and mask is None and module.is_causal)))
    handles = [backbone.model.rotary_emb.register_forward_pre_hook(rotary_before, with_kwargs=True),
               backbone.model.layers[0].self_attn.register_forward_pre_hook(attention_before, with_kwargs=True)]
    try:
        for step in range(3):
            mask = torch.ones(seq.shape[:2], dtype=torch.long, device=seq.device)
            role = f'cached_{step}'
            cached = call(inputs_embeds=seq if step == 0 else seq[:, -1:],
                          attention_mask=mask, past_key_values=past, use_cache=True, return_dict=True)
            logits = cached.logits[:, -1].float()
            role = f'full_{step}'
            full = call(inputs_embeds=seq, attention_mask=mask,
                        use_cache=False, return_dict=True).logits[:, -1].float()
            comparison = metrics(logits, full, atol, rtol)
            check = dict(step=step, sequence_length=seq.shape[1], **comparison)
            if step == 0 and first_logits is not None:
                check['generation_prefill'] = metrics(logits.cpu(), first_logits, atol, rtol)
            past = cached.past_key_values
            lengths = [layer.keys.shape[-2] for layer in past.layers]
            values_lengths = [layer.values.shape[-2] for layer in past.layers]
            expected = seq.shape[1]
            check['cache_structure_equal'] = bool(past.get_seq_length() == expected
                 and len(lengths) == len(backbone.model.layers)
                 and all(n == expected for n in lengths+values_lengths))
            cached_positions, full_positions = position_records[-2:]
            check['actual_position_ids_equal'] = (
                cached_positions['call'] == f'cached_{step}'
                and full_positions['call'] == f'full_{step}'
                and cached_positions['position_ids'] == [list(range(expected)) if step == 0 else [expected-1]]
                and full_positions['position_ids'] == [list(range(expected))])
            check['passed'] = bool(check['finite'] and check['allclose'] and check['argmax_equal']
                 and check['cache_structure_equal'] and check['actual_position_ids_equal']
                 and check.get('generation_prefill', {}).get('allclose', True))
            checks.append(check)
            if not check['finite'] or not check['cache_structure_equal'] or not check['actual_position_ids_equal']:
                break
            if step < 2:
                token = int(logits.argmax(-1).item()) if fixed_continuation is None else fixed_continuation[step]
                continuation.append(token)
                token_tensor = torch.tensor([[token]], dtype=torch.long, device=seq.device)
                # Shadow references use the identical BF16 embedding value cast to FP32.
                seq = torch.cat([seq, backbone.model.embed_tokens(token_tensor).to(seq.dtype)], dim=1)
    finally:
        for handle in handles:
            handle.remove()
    return dict(status='PASS' if len(checks) == 3 and all(c['passed'] for c in checks) else 'FAILED',
                checks=checks, continuation_token_ids=continuation,
                rope_positions=position_records, first_layer_attention=trace)


def diagnose(model, prefix, native):
    """Measure both precision paths without modifying production weights."""
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from torch.func import functional_call
    from .runtime import autocast
    fixed = native['continuation_token_ids']
    report = dict(status='DIAGNOSTICS_ONLY', generation_protocol_changed=False,
                  fp32_weight_source='exact_cast_of_loaded_BF16_text_backbone',
                  prefix_source='captured_actual_BF16_multimodal_embeddings',
                  fixed_continuation_token_ids=fixed, fp32_prefix_limit=1024)
    if len(fixed) != 2:
        report['diagnosis'] = 'STRUCTURAL_OR_NONFINITE_FAILURE_UNRESOLVED'
        return report
    # Full math attention on very long recordings can be expensive. A skipped
    # diagnostic remains unresolved and never truncates the production audio.
    if prefix.shape[1] > 1024:
        report.update(diagnosis='UNRESOLVED_DIAGNOSTIC_SIZE_LIMIT', skipped=True)
        return report
    try:
        with torch.inference_mode(), autocast(prefix.device), sdpa_kernel(SDPBackend.MATH):
            report['bf16_math'] = run_reference(model.backbone, prefix, atol=.125, rtol=.02,
                                                 fixed_continuation=fixed)
    except Exception as exc:
        report['bf16_math'] = dict(status='ERROR', error=repr(exc), traceback=traceback.format_exc())
    params, buffers = {}, {}
    originals = list(model.backbone.named_parameters()) + list(model.backbone.named_buffers())
    try:
        # functional_call restores the original parameter objects on every call,
        # including exceptions. No model.float()/bfloat16() roundtrip is used.
        with torch.inference_mode():
            params = {n: p.float() for n, p in model.backbone.named_parameters()}
            buffers = {n: b.float() if b.is_floating_point() else b.clone()
                       for n, b in model.backbone.named_buffers()}
            def shadow(**kwargs):
                return functional_call(model.backbone, (params, buffers), (), kwargs,
                                       tie_weights=True, strict=True)
            with torch.autocast(prefix.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
                report['fp32_math'] = run_reference(model.backbone, prefix.float(),
                    atol=1e-4, rtol=1e-4, fixed_continuation=fixed, call=shadow)
    except Exception as exc:
        report['fp32_math'] = dict(status='ERROR', error=repr(exc), traceback=traceback.format_exc())
    finally:
        params.clear(); buffers.clear()
        now = dict(list(model.backbone.named_parameters()) + list(model.backbone.named_buffers()))
        report['original_parameter_and_buffer_objects_restored'] = all(now.get(n) is obj for n, obj in originals)
        if not report['original_parameter_and_buffer_objects_restored']:
            raise RuntimeError('diagnostic functional_call did not restore original model objects')
    if report['fp32_math']['status'] == 'PASS':
        if report['bf16_math']['status'] == 'PASS':
            report['diagnosis'] = 'DEFAULT_SDPA_DISPATCH_CONTRIBUTES_SUPPORTED'
        elif report['bf16_math']['status'] == 'FAILED':
            report['diagnosis'] = 'LOW_PRECISION_SHAPE_DEPENDENT_NUMERICS_SUPPORTED'
        else:
            report['diagnosis'] = 'FP32_REFERENCE_PASSES_BF16_DIAGNOSTIC_UNRESOLVED'
    else:
        report['diagnosis'] = 'CACHE_OR_NUMERICAL_ISSUE_UNRESOLVED'
    return report


def structural_behavior_passed(result):
    checks = result.get('checks', [])
    return (len(checks) == 3 and [c.get('step') for c in checks] == [0, 1, 2]
            and all(c.get('finite') is True and c.get('argmax_equal') is True
                    and c.get('actual_position_ids_equal') is True
                    and c.get('cache_structure_equal') is True for c in checks))


def assess(report):
    """Preserve the old metric, with an explicit independently supported route.

    Raw BF16 logits need not be allclose across GEMM/attention shapes. We never
    increase the old tolerances. On drift, require strict FP32 cache equivalence,
    unchanged native prefill, intact structure and same native BF16 top1. This
    establishes these sampled cache controls, not bitwise BF16 equivalence or
    identical no-cache generation for every subsequent token.
    """
    report['validation_policy'] = POLICY
    report['strict_bf16_status'] = report['status']
    native_ok = structural_behavior_passed(report)
    first = (report.get('checks') or [{}])[0]
    prefill = first.get('generation_prefill', {})
    prefill_ok = (first.get('allclose') is True and prefill.get('finite') is True
                  and prefill.get('allclose') is True and prefill.get('argmax_equal') is True)
    diagnostic = report.get('diagnostics', {})
    fp32 = diagnostic.get('fp32_math', {})
    bf16_math = diagnostic.get('bf16_math', {})
    fp32_ok = (fp32.get('status') == 'PASS' and structural_behavior_passed(fp32)
                and all(c.get('allclose') is True for c in fp32.get('checks', [])))
    drift_supported = (native_ok and prefill_ok and structural_behavior_passed(bf16_math)
                       and fp32_ok and diagnostic.get('original_parameter_and_buffer_objects_restored') is True
                       and diagnostic.get('fixed_continuation_token_ids') == report.get('continuation_token_ids')
                       and len(report.get('continuation_token_ids', [])) == 2)
    strict_ok = report['strict_bf16_status'] == 'PASS' and native_ok and prefill_ok
    report['status'] = 'PASS' if strict_ok or drift_supported else 'FAILED'
    report['validation_route'] = ('STRICT_NATIVE_BF16' if strict_ok else
        'STRICT_FP32_WITH_NATIVE_BF16_TOP1' if drift_supported else 'REJECTED')
    report['bf16_logits_equivalent_within_original_tolerance'] = report['strict_bf16_status'] == 'PASS'
    report['numerical_drift_recorded'] = bool(drift_supported and not strict_ok)
    return report


def reference(model, prefix, first_logits, device):
    import torch
    from .runtime import autocast
    atol, rtol = (.125, .02) if prefix.dtype == torch.bfloat16 else (1e-5, 1e-5)
    with torch.inference_mode(), autocast(device):
        report = run_reference(model.backbone, prefix, atol=atol, rtol=rtol, first_logits=first_logits)
    report['controlled_continuation_after_eos'] = True
    if report['status'] != 'PASS':
        report['diagnostics'] = diagnose(model, prefix, report)
        report['diagnosis'] = report['diagnostics']['diagnosis']
    report = assess(report)
    if report['status'] != 'PASS':
        raise CacheReferenceError(report)
    return report
