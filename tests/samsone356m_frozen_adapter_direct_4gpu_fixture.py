"""Small real four-block Whisper + native32 Llama; production weights stay remote."""
from types import SimpleNamespace
import torch
from samsone_stage1 import common
common.vendor()
from test_samsone356m_s2_l14_25x3_concat_gate import tiny_bundle as parent_bundle, tokenizer_files
from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.adapters import AdapterConfig
from samsone356m_s2_l14_25x3_frozen_adapter_direct_4gpu.model import TrainingModel


def tiny_bundle(text_dir, width=16, attention="sdpa", production=False):
    from transformers import WhisperConfig
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    from samsone.models.audio import AudioEncoderWithPooling, WhisperAudioEncoder
    from samsone.models.audio.poolers import FixedLengthAudioEmbeddingsPooler
    from samsone.models.projectors import NonLinearProjector
    native, instance, audit = parent_bundle(text_dir, width=width, attention=attention, wrap=False)
    cfg = AdapterConfig() if production else AdapterConfig(audio_width=8, memory_tokens=5,
        attention_width=8, attention_heads=2, ffn_width=8, mixer_rank=4, lora_rank=2, lora_alpha=4.)
    encoder = WhisperAudioEncoder.__new__(WhisperAudioEncoder)
    torch.nn.Module.__init__(encoder)
    wc = WhisperConfig(d_model=cfg.audio_width, encoder_layers=4,
        encoder_attention_heads=6 if production else 2, encoder_ffn_dim=1536 if production else 16,
        num_mel_bins=80 if production else 8, max_source_positions=1500 if production else 50,
        dropout=0., attention_dropout=0., activation_dropout=0., encoder_layerdrop=0.)
    wc._attn_implementation = attention
    encoder.encoder = WhisperEncoder(wc)
    native.audio_encoder = AudioEncoderWithPooling(encoder, FixedLengthAudioEmbeddingsPooler(50))
    native.projector = NonLinearProjector(cfg.audio_width, width, dropout_p=.5)
    class Features:
        def __call__(self, wave, mask):
            # Synthetic mel features; real SoundFile/resampling/mono/crop still run.
            values = wave.mean() + torch.sin(torch.arange(800, dtype=torch.float32) * .1).reshape(1, 8, 100) * .2
            return {"input_features": values}
    instance.feature_extractor = Features()
    wrapped = TrainingModel(native, cfg)
    return wrapped, instance, {**audit, "fixture": "real small Whisper4/Llama32; synthetic mel features"}
