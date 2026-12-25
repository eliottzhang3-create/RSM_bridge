"""Strict original504 step214 model-only load, then explicit V2-A upgrade."""
import random
import json
from pathlib import Path
from samsone_stage1 import audio, common
from samsone_stage1.runtime import tensor_fingerprint, tokenizer_contract

def load_checkpoint(model,path):
    """Inherit every trained tensor; never restore source Adam/RNG/progress."""
    import torch
    from .contract import SOURCE_CONTRACT,identity,digest
    from .recurrent import install
    spec=SOURCE_CONTRACT
    # Original504 uses torch.save ZIP format. Map storage lazily so the source
    # Adam tensors never become anonymous resident copies on every GPU rank.
    before=identity(path);saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if identity(path)!=before:raise ValueError('step214 source changed while reading')
    if not isinstance(saved,dict) or not isinstance(saved.get('contract'),dict):raise ValueError('complete original504 source contract required')
    bind=saved['contract'];ancestor=bind.get('initialization',{})
    if (saved.get('schema_version')!=spec['schema'] or saved.get('route')!=spec['route'] or saved.get('stage')!=spec['stage']
            or type(saved.get('total_step')) is not int or saved.get('total_step')!=spec['step'] or bind.get('recipe')!=spec['recipe'] or bind.get('code')!=spec['code']
            or saved.get('contract_sha256')!=digest(bind) or not isinstance(ancestor,dict)
            or ancestor.get('sha256')!=spec['published_sha256']):
        raise ValueError('requires original Joint4 schema504 step214 source/recipe/code/published ancestor')
    if (bind.get('geometry')!=spec['geometry'] or saved.get('cursor')!=spec['cursor']
            or saved.get('training_phase')!=spec['training_phase'] or saved.get('scheduler')!=spec['scheduler']
            or saved.get('epochs')!=spec['epochs'] or saved.get('text_epochs')!=spec['text_epochs']
            or saved.get('precision')!='float32' or saved.get('autocast') is not False
            or saved.get('grad_scaler','missing') is not None):
        raise ValueError('source step214 FP32/cursor/phase/schedule differs')
    state=saved.get('state_dict')
    if not isinstance(state,dict) or not state:raise ValueError('complete source model state required')
    model.float()  # overwrite no_init/BF16 native skeleton before MeSH install audits
    native={'audio_lm.'+n:v for n,v in model.state_dict().items()}
    if not set(native).issubset(state):raise ValueError('missing source native tensors')
    def check(expected):
        for n,v in expected.items():
            actual=state[n]
            if not torch.is_tensor(actual) or actual.shape!=v.shape or actual.dtype!=v.dtype or not bool(torch.isfinite(actual).all()):
                raise ValueError('invalid FP32 source tensor: '+n)
    check(native)
    aliases=['audio_lm.text_model.'+n for n in ('model.model.embed_tokens.weight','model.lm_head.weight','embedding_layer.weight')]
    if not all(torch.equal(state[aliases[0]],state[n]) for n in aliases):raise ValueError('tied source aliases differ')
    model.load_state_dict({n.removeprefix('audio_lm.'):state[n] for n in native},strict=True)
    core=install(model.text_model.model,model.projector)
    # Installation allocates placeholders, including P2. Complete strict loading
    # below overwrites ALL placeholders; no initialization/copy occurs afterwards.
    expected={'audio_lm.'+n:v for n,v in model.state_dict().items()}
    added={'audio_lm.text_model.model.model.repool.'+n for n in ('fusion_scale','window_gate_scale','window_gate_bias')}
    if set(expected)-set(state)!=added or not set(state).issubset(expected):
        raise ValueError('source must miss exactly the three new V2-A vectors; no other missing/extra tensors')
    check({n:v for n,v in expected.items() if n not in added})
    # Verify source504 freezing, independently of the destination's block3
    # trainability. The original source froze ALL Whisper parameters.
    aliases_set=set(aliases)
    def source_trainable(n):
        return n.startswith(('audio_lm.projector.','audio_lm.text_model.')) and n not in aliases_set
    frozen=digest({n:tensor_fingerprint(v) for n,v in state.items() if not source_trainable(n)})
    if saved.get('frozen_sha256')!=frozen:raise ValueError('source504 frozen digest differs')
    merged={n.removeprefix('audio_lm.'):v for n,v in state.items()}
    for n in added:merged[n.removeprefix('audio_lm.')]=torch.zeros_like(expected[n])
    # Exact checked union, strict=True, never a broad strict=False fallback.
    model.load_state_dict(merged,strict=True)
    for n,v in model.state_dict().items():
        key='audio_lm.'+n
        if key in state and not torch.equal(v,state[key]):raise ValueError('source tensor transfer changed: '+n)
        if key in added and bool(v.count_nonzero()):raise ValueError('new V2-A vectors must be zero')
    if model.text_model.embedding_layer.weight is not model.text_model.model.lm_head.weight:raise ValueError('embedding/head tie lost')
    first=list(model.projector.parameters());second=list(core.repool.projector2.parameters())
    if {id(p) for p in first}&{id(p) for p in second}:raise ValueError('P2 shares P1 Parameter objects')
    if {p.data_ptr() for p in first}&{p.data_ptr() for p in second}:raise ValueError('P2 shares P1 storage')
    from .contract import LORA
    if LORA:
        from .lora import install as install_lora
        install_lora(core)
    if identity(path)!=before:raise ValueError('step214 source changed during initialization')
    return dict(source_identity=before,source_step=spec['step'],source_schema=spec['schema'],source_route=spec['route'],
        source_dataset_seal=bind.get('dataset_seal'),source_dtypes=sorted({str(v.dtype) for v in state.values()}),
        source_load_mode='CPU mmap storage; model tensors copied; source Adam/RNG/progress not restored',
        inherited_routers=True,fresh_original_routers_initialized=False,repool_initialized=False,repool_inherited=True,
        independent_projector_copied=False,independent_projector_inherited=True,all_source_model_values_inherited=True,
        lora_initialized=bool(LORA),new_v2a_parameters=12,new_v2a_vectors_zero=True,source_frozen_rule='original504_allWhisper_frozen',optimizer_loaded=False,
        scheduler_loaded=False,rng_loaded=False,cursor_loaded=False)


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
    source_audit=load_checkpoint(model,args.checkpoint)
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

