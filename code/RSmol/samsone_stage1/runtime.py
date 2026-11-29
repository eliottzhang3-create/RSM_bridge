"""Offline Samsone construction and observation with explicit SoundFile inputs."""
from __future__ import annotations

import json
import random
from pathlib import Path
import time

from . import audio, common


def tensor_fingerprint(value):
    import hashlib
    tensor = value.detach().cpu().contiguous()
    # Byte view supports BF16 without asking NumPy to represent that dtype.
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                sha256=hashlib.sha256(tensor.view(__import__('torch').uint8).numpy().tobytes()).hexdigest())


def tokenizer_contract(tokenizer):
    expected = json.loads((common.PACKAGE/'upstream_manifest.json').read_text())
    actual = dict(vocab_size=len(tokenizer), vocab_sha256=common.sha(tokenizer.get_vocab()),
                  special_ids=sorted(tokenizer.all_special_ids),
                  tokenizer_path=str(getattr(tokenizer, 'name_or_path', 'unknown')))
    if (actual['vocab_size'] != expected['tokenizer_vocab_size'] or
            actual['vocab_sha256'] != expected['tokenizer_vocab_sha256']):
        raise ValueError('SmolLM2 tokenizer vocabulary/IDs differ from the upstream Samsone reference: '
                         f"expected_size={expected['tokenizer_vocab_size']}, "
                         f"expected_sha256={expected['tokenizer_vocab_sha256']}, "
                         f'actual={json.dumps(actual, ensure_ascii=True, sort_keys=True)}')
    if actual['special_ids'] != expected['tokenizer_special_ids']:
        raise ValueError('tokenizer special IDs differ from the upstream reference: '
                         f"expected={expected['tokenizer_special_ids']}, "
                         f'actual={json.dumps(actual, ensure_ascii=True, sort_keys=True)}')
    return actual


def load_checkpoint(model, checkpoint):
    """Strict complete model-only load, including alias values before copying."""
    import torch
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = payload.get('state_dict') if isinstance(payload, dict) else None
    if not isinstance(state, dict) or not state or not all(k.startswith('audio_lm.') for k in state):
        raise ValueError('expected complete Samsone AudioLMExperiment state_dict with audio_lm. keys')
    state = {k.removeprefix('audio_lm.'): v for k, v in state.items()}
    expected = model.state_dict()
    if set(state) != set(expected):
        raise ValueError(f'checkpoint keys differ: missing={sorted(set(expected)-set(state))}, extra={sorted(set(state)-set(expected))}')
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[name].shape:
            raise ValueError(f'invalid checkpoint tensor/shape: {name}')
        if value.is_floating_point() and (value.dtype not in (torch.float32, torch.bfloat16) or not torch.isfinite(value).all()):
            raise ValueError(f'invalid checkpoint floating dtype/values: {name}')
        if not value.is_floating_point() and value.dtype != expected[name].dtype:
            raise ValueError(f'checkpoint non-floating dtype differs: {name}')
    aliases = ('text_model.model.model.embed_tokens.weight', 'text_model.model.lm_head.weight',
               'text_model.embedding_layer.weight')
    if not all(name in state for name in aliases) or not all(torch.equal(state[aliases[0]], state[name]) for name in aliases):
        raise ValueError('checkpoint tied embedding aliases conflict')
    model.float()
    model.load_state_dict(state, strict=True)
    for name, value in model.state_dict().items():
        wanted = state[name].to(dtype=value.dtype)
        if not torch.equal(value, wanted):
            raise ValueError(f'loaded value differs from checkpoint: {name}')
    if model.text_model.model.get_input_embeddings().weight is not model.text_model.model.get_output_embeddings().weight:
        raise ValueError('embedding/output weights are not tied')
    source_dtypes = sorted({str(value.dtype) for value in state.values()})
    del state, payload, expected
    return source_dtypes


def construct(args, device='cpu', dtype='float32'):
    common.offline()
    common.validate_whisper_reference(args.whisper_dir)
    common.vendor()
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from samsone.inference.models import Samsone134M, _build_pruned_token_map
    from samsone.models.audio import AudioEncoderWithPooling, WhisperAudioEncoder, HuggingFaceAudioEmbeddingsPooler
    from samsone.models.multimodal import AudioLM
    from samsone.models.projectors import NonLinearProjector
    from samsone.models.text.lm import HuggingFaceLM, GenerationConfig
    from samsone.data.preprocessing.audio import WhisperFeatureExtractor, ToMono, CropOrPad

    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    if device != 'cpu':
        if not torch.cuda.is_available():
            raise RuntimeError('stage-one probe requires a CUDA GPU; CPU is only for preflight')
        torch.cuda.set_device(device)
        torch.cuda.manual_seed_all(1234)
        if dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('requested BF16 is unsupported by this GPU')
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_dir, local_files_only=True)
    token_audit = tokenizer_contract(tokenizer)
    token_map_path = common.PACKAGE/'prune_map.json'
    token_map = {int(k): int(v) for k, v in json.loads(token_map_path.read_text()).items()}
    if token_map != _build_pruned_token_map(tokenizer) or len(token_map) != 34111:
        raise ValueError('pruned token mapping differs from native Samsone')
    config = AutoConfig.from_pretrained(args.text_model_dir, local_files_only=True)
    required = dict(model_type='llama', hidden_size=576, num_hidden_layers=30,
                    intermediate_size=1536, num_attention_heads=9, num_key_value_heads=3,
                    rope_theta=100000, rms_norm_eps=1e-5, eos_token_id=0,
                    bos_token_id=0, tie_word_embeddings=True)
    if any(getattr(config, key, None) != value for key, value in required.items()):
        raise ValueError('Samsone134M requires the original SmolLM2-135M architecture/config')
    audio_config = AutoConfig.from_pretrained(args.whisper_dir, local_files_only=True)
    if (audio_config.model_type, audio_config.d_model, audio_config.encoder_layers,
            audio_config.encoder_attention_heads, audio_config.encoder_ffn_dim,
            audio_config.num_mel_bins, audio_config.max_source_positions) != ('whisper', 384, 4, 6, 1536, 80, 1500):
        raise ValueError('expected the original Whisper-tiny audio encoder config')
    # Only config/tokenizer/feature-extractor assets are used. All model values
    # subsequently come from the complete Samsone checkpoint.
    text_model = HuggingFaceLM(args.text_model_dir, GenerationConfig(),
                              prune_tokens_map_path=str(token_map_path), load_pretrained_weights=False)
    audio_encoder = AudioEncoderWithPooling(
        WhisperAudioEncoder(args.whisper_dir, load_pretrained_weights=False),
        HuggingFaceAudioEmbeddingsPooler('openai/whisper-tiny'))
    model = AudioLM(audio_encoder, NonLinearProjector(384, 576, dropout_p=0.5), text_model)
    source_dtypes = load_checkpoint(model, args.checkpoint)
    # Use original public methods without its online/cache asset constructor.
    instance = Samsone134M.__new__(Samsone134M)
    instance.device = torch.device(device)
    instance.dtype = getattr(torch, dtype)
    instance.max_new_tokens = 100
    instance.model = model.to(device=device, dtype=instance.dtype).eval()
    instance.model.requires_grad_(False)
    instance.feature_extractor = WhisperFeatureExtractor(args.whisper_dir, sample_rate=16000)
    instance.to_mono, instance.crop_or_pad = ToMono(), CropOrPad(480000)
    instance._original_to_pruned_token_id = {v: k for k, v in token_map.items()}
    if model.text_model.model.config.use_cache is not True:
        raise ValueError('native SmolLM2 cache configuration is not enabled')
    extractor = instance.feature_extractor.feature_extractor
    if (extractor.feature_size, extractor.sampling_rate, extractor.hop_length,
            extractor.n_fft, extractor.n_samples) != (80, 16000, 160, 400, 480000):
        raise ValueError('Whisper feature-extractor settings differ from the native frontend')
    if any(module.training for module in model.modules()) or any(p.dtype != instance.dtype for p in model.parameters()):
        raise ValueError('model eval/precision policy was not applied to all parameters')
    audit = dict(status='MODEL_LOADED', checkpoint=str(args.checkpoint),
                 checkpoint_sha256=common.file_sha(args.checkpoint), state_entries=len(model.state_dict()),
                 source_dtypes=source_dtypes, destination_dtype=dtype,
                 tokenizer=token_audit, pruned_vocab_size=len(token_map),
                 physical_layers=len(model.text_model.model.model.layers),
                 parameter_count=sum(p.numel() for p in model.parameters()),
                 strict_load=True, loaded_values_exact=True, tied_weights=True,
                 learned_sep=tensor_fingerprint(model.sep_token),
                 text_model_dir=args.text_model_dir, whisper_dir=args.whisper_dir,
                 text_config=model.text_model.model.config.to_dict(),
                 feature_extractor_config=extractor.to_dict(),
                 whisper_config=audio_encoder.encoder.encoder.config.to_dict(),
                 implementation='vendored_upstream_with_soundfile_input_and_offline_constructor',
                 audio_backend=dict(audio.BACKEND),
                 model_import=str(Path(__import__('samsone').__file__).resolve()),
                 optimizer_created=False, tf32=False)
    return instance, audit


def generate(instance, paths, prompt, *, observers=True):
    import torch
    lm = instance.model.text_model.model
    captured, handles, trace = {}, [], []
    metadata = dict(audio=[], audio_backend=dict(audio.BACKEND), checked_forwards=0, audio_encoder_calls=0)
    original_generate = lm.generate
    had_override = 'generate' in lm.__dict__
    old_override = lm.__dict__.get('generate')

    def mono_input(_module, values):
        metadata['audio'].append(dict(resampled_channels=int(values[0].shape[0]),
                                      resampled_samples=int(values[0].shape[-1])))

    def crop_output(_module, _values, output):
        metadata['audio'][-1]['processed_waveform'] = tensor_fingerprint(output[0])

    def features(_module, _values, output):
        metadata['audio'][-1]['features'] = {key: tensor_fingerprint(value) for key, value in output.items()}

    def encoder(_module, _values, output):
        metadata['audio_encoder_calls'] += 1
        if output[0].shape[1:] != (50, 384) or not torch.isfinite(output[0]).all():
            raise ValueError('native encoder did not return finite 50x384 audio tokens')

    def begin(_module, _values, kwargs):
        trace.clear()
        if kwargs.get('use_cache', lm.config.use_cache) is False:
            raise ValueError('native generation unexpectedly disabled cache')

    def finish(_module, _values, output):
        if trace != list(range(30)) or not torch.isfinite(output.logits[:, -1, :]).all():
            raise ValueError(f'invalid native LM trajectory/logits: {trace}')
        if output.logits.dtype != instance.dtype:
            raise ValueError(f'LM logits dtype differs: {output.logits.dtype}')
        metadata['checked_forwards'] += 1

    def capture(**kwargs):
        prefix = kwargs['inputs_embeds']
        if prefix.dtype != instance.dtype or not torch.isfinite(prefix).all():
            raise ValueError('native prefix has invalid dtype/values')
        captured['prefix'] = tensor_fingerprint(prefix)
        captured['prefix_attention_mask'] = kwargs['attention_mask'][0].cpu().tolist()
        output = original_generate(**kwargs)
        captured['generated_token_ids'] = output[0].detach().cpu().tolist()
        return output

    started = time.monotonic()
    lm.generate = capture
    try:
        if observers:
            handles += [instance.to_mono.register_forward_pre_hook(mono_input),
                        instance.crop_or_pad.register_forward_hook(crop_output),
                        instance.feature_extractor.register_forward_hook(features),
                        instance.model.audio_encoder.register_forward_hook(encoder),
                        lm.register_forward_pre_hook(begin, with_kwargs=True),
                        lm.register_forward_hook(finish)]
            for index, layer in enumerate(lm.model.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m, _v, i=index: trace.append(i)))
        with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
            text = instance(audio=paths, prompt=prompt)
    finally:
        if had_override:
            lm.generate = old_override
        else:
            del lm.generate
        for handle in handles:
            handle.remove()
    ids = captured['generated_token_ids']
    mapped = [instance.model.text_model.tokens_map[i] for i in ids]
    decoded = instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=True)
    if decoded.strip() != text:
        raise ValueError('public API output differs from the native decoded token IDs')
    if len(ids) > 100 or (0 in ids and ids.index(0) != len(ids)-1):
        raise ValueError('generation violates native max100/EOS stopping')
    if observers and (metadata['audio_encoder_calls'] != 1 or metadata['checked_forwards'] != len(ids)):
        raise ValueError('unexpected audio encoder/LM generation call counts')
    normalized = instance._normalise_prompt(prompt) + ' answer: '
    tokens = instance._tokenize(normalized)
    captured.update(generated_original_token_ids=mapped, generated_text=text,
                    generated_text_before_strip=decoded,
                    generated_text_with_special_tokens=instance.model.text_model.tokenizer.decode(mapped, skip_special_tokens=False),
                    prompt_normalized=normalized, prompt_token_ids=tokens['input_ids'][0].cpu().tolist(),
                    stop_reason='eos_token' if ids and ids[-1] == 0 else 'max_new_tokens',
                    generation_seconds=time.monotonic()-started, **metadata)
    return captured
