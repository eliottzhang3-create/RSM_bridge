"""Complete original498 step214 model-only initialization; fresh training state."""
import random
import json
from pathlib import Path
from samsone_stage1 import audio, common
from samsone_stage1.runtime import tensor_fingerprint, tokenizer_contract


def load_model_checkpoint(model, checkpoint):
    """Install the full architecture, then inherit every trained FP32 tensor."""
    import torch
    from .contract import PACKAGE, digest, geometry, cursor, lrs_at, identity
    from .model import trainable_name
    from .recurrent import install
    source=json.loads((PACKAGE/'source_contract_498.json').read_text(encoding='utf-8'))
    before=identity(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if identity(checkpoint)!=before:raise ValueError('initialization checkpoint changed while loading')
    if not isinstance(saved,dict):raise ValueError('expected original498 training checkpoint')
    binding=saved.get('contract',{})
    if (any(saved.get(k)!=source[k] for k in ('schema_version','route','stage','total_step'))
            or not isinstance(binding,dict) or binding.get('recipe')!=source['recipe']
            or binding.get('code')!=source['code'] or saved.get('contract_sha256')!=digest(binding)
            or binding.get('initialization',{}).get('sha256')!=source['published_sha256']):
        raise ValueError('expected original498 step214 producer/recipe/published ancestry')
    g=binding.get('geometry',{});step=source['total_step']
    if (not isinstance(g,dict) or g!=geometry(g.get('rows',0)) or not 1<=step<g['total_steps']
            or saved.get('cursor')!=list(cursor(step,g)) or saved.get('epochs')!=2
            or saved.get('precision')!='float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler','missing') is not None
            or saved.get('scheduler')!={'completed_updates':step,'next_lrs':lrs_at(step,g)}
            or binding.get('context_limit')!=8192):
        raise ValueError('source step214 geometry/cursor/FP32/schedule metadata differs')
    state=saved.get('state_dict',{})
    # Config-only HF construction honors config.torch_dtype (BF16 in the
    # released LM config). Normalize destination storage BEFORE validating or
    # copying the FP32 training checkpoint, without rounding source values.
    construction_dtypes=sorted({str(v.dtype) for v in model.state_dict().values()})
    model.float()
    native={'audio_lm.'+n:v for n,v in model.state_dict().items()}
    if not isinstance(state,dict) or not set(native).issubset(state):
        raise ValueError('initialization native model state inventory differs')
    def validate_tensors(expected):
        for name,original in expected.items():
            value=state[name]
            if not torch.is_tensor(value):raise ValueError('invalid initialization tensor type: '+name)
            if value.shape!=original.shape:
                raise ValueError(f'invalid initialization tensor shape: {name}; source={tuple(value.shape)} target={tuple(original.shape)}')
            if value.dtype!=original.dtype:
                raise ValueError(f'invalid initialization tensor dtype: {name}; source={value.dtype} expected={original.dtype}')
            if not bool(torch.isfinite(value).all()):raise ValueError('invalid initialization tensor nonfinite values: '+name)
    validate_tensors(native)
    aliases=['audio_lm.text_model.'+n for n in
        ('model.model.embed_tokens.weight','model.lm_head.weight','embedding_layer.weight')]
    if not all(torch.equal(state[aliases[0]],state[n]) for n in aliases):raise ValueError('source tied embedding aliases disagree')
    # The vendor constructs native layers with no_init_weights(). Their empty
    # storage may contain NaNs, for which torch.equal(x,x) is False. Materialize
    # the validated native checkpoint tensors before install's strict inherited
    # value check; retain that check unchanged. Learned extras are loaded below.
    model.load_state_dict({n.removeprefix('audio_lm.'):state[n] for n in native},strict=True)
    for name,value in model.state_dict().items():
        if not torch.equal(value,state['audio_lm.'+name]):raise ValueError('loaded native initialization differs: '+name)
    core=install(model.text_model.model)
    expected={'audio_lm.'+n:v for n,v in model.state_dict().items()}
    if set(state)!=set(expected):raise ValueError('initialization model state inventory differs')
    validate_tensors({n:v for n,v in expected.items() if n not in native})
    frozen=digest({n:tensor_fingerprint(v) for n,v in state.items() if not trainable_name(n)})
    if frozen!=saved.get('frozen_sha256'):raise ValueError('source frozen tensor fingerprint differs')
    model.load_state_dict({n.removeprefix('audio_lm.'):v for n,v in state.items()},strict=True)
    for name,value in model.state_dict().items():
        if not torch.equal(value,state['audio_lm.'+name]):raise ValueError('loaded initialization differs: '+name)
    if model.text_model.embedding_layer.weight is not model.text_model.model.lm_head.weight:
        raise ValueError('embedding/output tie lost during initialization')
    if identity(checkpoint)!=before:raise ValueError('initialization checkpoint changed during strict transfer')
    # The source optimizer, scheduler, cursor and RNG are metadata only. No
    # load_state_dict/restore operation is performed on any training state.
    audit=dict(initialization_identity=before,checkpoint_sha256=before['sha256'],
        source_schema=source['schema_version'],source_step=step,source_contract_sha256=saved['contract_sha256'],
        source_code=source['code'],source_dataset_seal=binding.get('dataset_seal'),
        source_dtypes=sorted({str(v.dtype) for v in state.values()}),
        mesh_added_parameters=sum(p.numel() for p in core.routers.parameters()),
        acoustic_added_parameters=sum(p.numel() for p in core.acoustic.parameters()),
        strict_load=True,loaded_values_exact=True,all_model_tensors_inherited=True,
        native_model_loaded_before_mesh_install=True,
        construction_dtypes=construction_dtypes,native_target_float32_before_load=True,
        fresh_original_routers_initialized=False,learned_routers_inherited=True,
        learned_acoustic_inherited=True,output_projection_rezeroed=False,query_norm_reset=False,
        optimizer_created=False,optimizer_loaded=False,scheduler_loaded=False,rng_loaded=False,data_cursor_loaded=False)
    return audit


def validate_assets(args):
    """CPU admission without loading checkpoint or base-model parameters."""
    from transformers import AutoConfig, AutoTokenizer
    common.offline()
    config = AutoConfig.from_pretrained(args.text_model_dir, local_files_only=True)
    required = dict(model_type='llama', hidden_size=960, num_hidden_layers=32,
                    intermediate_size=2560, num_attention_heads=15, num_key_value_heads=5,
                    rope_theta=100000, rms_norm_eps=1e-5, eos_token_id=0,
                    bos_token_id=0, tie_word_embeddings=True, vocab_size=49152,
                    hidden_act='silu',attention_bias=False,attention_dropout=0.0,
                    max_position_embeddings=8192,rope_scaling=None,rope_interleaved=False,
                    pretraining_tp=1,use_cache=True)
    differences = {k:dict(expected=v,actual=getattr(config,k,None)) for k,v in required.items()
                   if getattr(config,k,None)!=v}
    if differences:
        raise ValueError(f'Samsone356M requires original SmolLM2-360M config: {differences}')
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_dir, local_files_only=True)
    token_audit = tokenizer_contract(tokenizer)
    reference_tokenizer = AutoTokenizer.from_pretrained(
        Path(__file__).resolve().parent/'assets/smollm2-360m',local_files_only=True)
    reference = json.loads(reference_tokenizer.backend_tokenizer.to_str())
    if not getattr(tokenizer,'is_fast',False) or common.sha(json.loads(tokenizer.backend_tokenizer.to_str())) != common.sha(reference):
        raise ValueError('Samsone356M complete tokenizer BPE/normalizer/pre-tokenizer differs')
    common.vendor()
    from samsone.inference.models import _build_pruned_token_map
    mapping = {int(k):int(v) for k,v in json.loads((common.PACKAGE/'prune_map.json').read_text()).items()}
    if _build_pruned_token_map(tokenizer)!=mapping or len(mapping)!=34111:
        raise ValueError('Samsone356M native pruning map differs')
    return dict(status='ASSETS_READY',text_config=config.to_dict(),tokenizer=token_audit,
                tokenizer_backend_sha256=common.sha(reference),
                checkpoint_loaded=False)


def construct(args, device='cpu', dtype='float32'):
    common.offline()
    common.validate_whisper_reference(args.whisper_dir)
    common.vendor()
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from samsone.inference.models import Samsone356M, _build_pruned_token_map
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
    validate_assets(args)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model_dir, local_files_only=True)
    token_audit = tokenizer_contract(tokenizer)
    token_map_path = common.PACKAGE/'prune_map.json'
    token_map = {int(k): int(v) for k, v in json.loads(token_map_path.read_text()).items()}
    if token_map != _build_pruned_token_map(tokenizer) or len(token_map) != 34111:
        raise ValueError('pruned token mapping differs from native Samsone')
    config = AutoConfig.from_pretrained(args.text_model_dir, local_files_only=True)
    required = dict(model_type='llama', hidden_size=960, num_hidden_layers=32,
                    intermediate_size=2560, num_attention_heads=15, num_key_value_heads=5,
                    rope_theta=100000, rms_norm_eps=1e-5, eos_token_id=0,
                    bos_token_id=0, tie_word_embeddings=True)
    if any(getattr(config, key, None) != value for key, value in required.items()):
        raise ValueError('Samsone356M requires the original SmolLM2-360M architecture/config')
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
    model = AudioLM(audio_encoder, NonLinearProjector(384, 960, dropout_p=0.5), text_model)
    if dtype!='float32':raise ValueError('step214 initialization requires FP32')
    source_audit=load_model_checkpoint(model,args.checkpoint)
    source_dtypes=source_audit['source_dtypes']
    # Use original public methods without its online/cache asset constructor.
    instance = Samsone356M.__new__(Samsone356M)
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
                 implementation='isolated_Samsone356M_native_32x960_soundfile_offline_constructor',
                 audio_backend=dict(audio.BACKEND),
                 model_import=str(Path(__import__('samsone').__file__).resolve()),
                 optimizer_created=False, tf32=False)
    audit.update(source_audit)
    return instance, audit

