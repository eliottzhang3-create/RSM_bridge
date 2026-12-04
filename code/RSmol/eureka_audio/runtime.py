"""Single shared BF16/SDPA path for probes and complete evaluation."""
import contextlib
import random
import time
from . import common

def autocast(device):
    import torch
    return torch.autocast('cuda', dtype=torch.bfloat16) if str(device).startswith('cuda') else contextlib.nullcontext()

def construct(args, device='cuda:0'):
    common.offline()
    import numpy as np
    import torch
    from . import assets
    from .model import EurekaAudioConfig, EurekaSDPA, attention_audit
    from .inputs import NativeInputs
    if str(device).startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('GPU execution requires an allocated compute container')
    if str(device).startswith('cuda'):
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError('expected exactly one allocated BF16-capable GPU')
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    audit = assets.check(args.model_dir, payload_hashes=True)
    config = EurekaAudioConfig.from_pretrained(str(args.model_dir), local_files_only=True)
    model, info = EurekaSDPA.from_pretrained(str(args.model_dir), config=config,
                      torch_dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
    if (info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs')
            or set(info.get('unexpected_keys', [])) - set(audit['coverage']['allowed_unused_keys'])):
        raise ValueError(f'active model loading failed: {info}')
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    for name, value in model.named_parameters():
        if value.dtype != torch.bfloat16 or not torch.isfinite(value).all().item():
            raise ValueError(f'invalid loaded parameter: {name} / {value.dtype}')
    audit.update(loading_info=info, attention=attention_audit(model),
                 head_aliases=assets.compare_heads(args.model_dir, model),
                 precision='bfloat16', requested_attention='sdpa',
                 generation_config_defaults=model.generation_config.to_dict(),
                 sdpa_kernel_policy='PyTorch default dispatch; external flash-attn not used',
                 gpu_name=torch.cuda.get_device_name(0) if str(device).startswith('cuda') else None)
    processor = assets.processor_check(args.model_dir)
    return dict(model=model, inputs=NativeInputs(processor, args.model_dir), device=device), audit

def cache_reference(model, prefix, first_logits, device):
    """Exercise prefill + two controlled increments, even if generation stopped at EOS.

    Only the actual backbone input is replayed: the published outer CausalLM
    rebuilds inputs_embeds and clears mel on generation updates.
    """
    import torch
    seq = prefix.detach().clone()
    past, checks = None, []
    dtype = seq.dtype
    atol, rtol = (0.125, 0.02) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    with torch.inference_mode(), autocast(device):
        for step in range(3):
            mask = torch.ones(seq.shape[:2], dtype=torch.long, device=seq.device)
            cached = model.backbone(inputs_embeds=seq if step == 0 else seq[:, -1:],
                                    attention_mask=mask, past_key_values=past,
                                    use_cache=True, return_dict=True)
            logits = cached.logits[:, -1].float()
            full = model.backbone(inputs_embeds=seq, attention_mask=mask,
                                  use_cache=False, return_dict=True).logits[:, -1].float()
            same_top = torch.equal(logits.argmax(-1), full.argmax(-1))
            close = torch.allclose(logits, full, atol=atol, rtol=rtol)
            if step == 0:
                close = close and torch.allclose(logits.cpu(), first_logits, atol=atol, rtol=rtol)
            check = dict(step=step, sequence_length=seq.shape[1],
                         max_abs_error=(logits-full).abs().max().item(),
                         mean_abs_error=(logits-full).abs().mean().item(),
                         argmax_equal=same_top, allclose=close, atol=atol, rtol=rtol)
            checks.append(check)
            if not torch.isfinite(full).all() or not close or not same_top:
                raise ValueError(f'cached/full multimodal reference failed: {check}')
            past = cached.past_key_values
            if past.get_seq_length() != seq.shape[1] or len(past.layers) != len(model.backbone.model.layers):
                raise ValueError('invalid reference KV cache')
            next_id = logits.argmax(-1).unsqueeze(1)
            seq = torch.cat([seq, model.backbone.model.embed_tokens(next_id)], dim=1)
    return dict(status='PASS', checks=checks, controlled_continuation_after_eos=True)

def generate(instance, path, prompt, limit=100, controls=False, observers=True):
    import torch
    from .audio import digest_tensor
    model, builder, device = instance['model'], instance['inputs'], instance['device']
    prepared, detail = builder.prepare(path, prompt)
    ids = prepared['input_ids'].to(device)
    types = prepared['token_type_ids'].to(device)
    mel = prepared['mels'].to(device=device, dtype=torch.bfloat16)
    if ids.shape[1] + limit > model.config.max_position_embeddings:
        raise ValueError('full audio+text+generation exceeds context; no truncation')
    captured, handles = dict(audio_calls=0, cache_lengths=[], prefix=None, first_logits=None), []
    def count(_m, _args, _out):
        captured['audio_calls'] += 1
    def before(_m, _args, kwargs):
        if captured['prefix'] is None:
            value = kwargs['inputs_embeds']
            mask = kwargs.get('attention_mask')
            if mask is not None and not torch.all(mask == 1):
                raise ValueError('batch1 native prompt unexpectedly contains padding')
            captured['prefix'] = value.detach().clone()
    def after(_m, _args, out):
        cache = out.past_key_values
        if cache is None or len(cache.layers) != len(model.backbone.model.layers):
            raise ValueError('missing/incomplete native cache')
        length = cache.get_seq_length()
        expected = ids.shape[1] + len(captured['cache_lengths'])
        if length != expected or any(layer.keys.shape[-2] != length for layer in cache.layers):
            raise ValueError('native cache layer/sequence length differs')
        captured['cache_lengths'].append(length)
        logits = out.logits[:, -1].detach()
        if not torch.isfinite(logits).all():
            raise ValueError('nonfinite logits')
        if captured['first_logits'] is None:
            captured['first_logits'] = logits.float().cpu()
    if observers:
        handles = [model.audio_encoder.register_forward_hook(count),
                   model.backbone.register_forward_pre_hook(before, with_kwargs=True),
                   model.backbone.register_forward_hook(after)]
    gpu = str(device).startswith('cuda')
    if gpu:
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        with torch.inference_mode(), autocast(device):
            output = model.generate(input_ids=ids, token_type_ids=types,
                audio_input_ids=None, mel_batch_list=mel, max_new_tokens=limit,
                do_sample=False, num_beams=1, repetition_penalty=1.05, use_cache=True,
                temperature=1.0, top_p=1.0, top_k=50,
                pad_token_id=common.PAD, eos_token_id=common.EOS,
                return_dict_in_generate=True)
    finally:
        for handle in handles:
            handle.remove()
    if gpu:
        torch.cuda.synchronize()
    result_ids = output.sequences[0, ids.shape[1]:].cpu().tolist()
    filtered = [v for v in result_ids if v < len(builder.tokenizer.get_vocab())]
    if observers and (captured['audio_calls'] != 1 or len(captured['cache_lengths']) != len(result_ids)):
        raise ValueError('audio encoding or generation forward count differs')
    value = dict(generated_text=builder.tokenizer.decode(filtered, skip_special_tokens=True),
                 generated_token_ids=result_ids, decoded_token_ids=filtered,
                 filtered_token_count=len(result_ids)-len(filtered), max_new_tokens=limit,
                 stop_reason='eos_token' if result_ids and result_ids[-1] == common.EOS else 'max_new_tokens',
                 audio_encoder_calls=captured['audio_calls'] if observers else None,
                 cache_lengths=captured['cache_lengths'], seconds=time.monotonic()-start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated() if gpu else None,
                 input=detail)
    if observers:
        value['multimodal_embeddings_sha256'] = digest_tensor(captured['prefix'])
    if controls:
        value['cache_reference'] = cache_reference(model, captured['prefix'], captured['first_logits'], device)
        value['_first_logits'] = captured['first_logits']
    return value
