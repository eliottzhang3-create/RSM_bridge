"""Two explicit attention substitutions; all other model methods are upstream."""
from copy import deepcopy
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.models.whisper.configuration_whisper import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder as HFWhisperEncoder
from .upstream.configuration_eureka_audio import EurekaAudioConfig
from .upstream.modeling_eureka_audio import EurekaAudioForCausalLM as UpstreamModel
from .upstream.modeling_eureka_audio import WhisperEncoder as UpstreamWhisper

class SDPAWhisper(UpstreamWhisper):
    def __init__(self, config):
        nn.Module.__init__(self)
        config = WhisperConfig(**deepcopy(config))
        config._attn_implementation = 'sdpa'
        self.speech_encoder = HFWhisperEncoder(config)

class EurekaSDPA(UpstreamModel):
    def _build_llm_backbone(self):
        cfg = deepcopy(self.config.llm_config)
        cfg.pop('attn_implementation', None)
        cfg.pop('_attn_implementation', None)
        return AutoModelForCausalLM.from_config(
            AutoConfig.for_model(**cfg), attn_implementation='sdpa').to(torch.bfloat16)

    def _build_audio_encoder(self):
        return SDPAWhisper(self.config.audio_encoder_config).to(torch.bfloat16)

def attention_audit(model):
    whisper = model.audio_encoder.speech_encoder
    qwen = model.backbone.model
    values = {'whisper': [m.self_attn.config._attn_implementation for m in whisper.layers],
              'qwen3': [m.self_attn.config._attn_implementation for m in qwen.layers]}
    if not all(values.values()) or any(v != 'sdpa' for group in values.values() for v in group):
        raise ValueError(f'attention backend mismatch: {values}')
    return values
