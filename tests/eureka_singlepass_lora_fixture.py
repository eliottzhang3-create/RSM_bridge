"""Explicit small real Whisper/MoE/Qwen3-28 fixture, full native tokenizer."""
from types import SimpleNamespace
import torch
from test_eureka_eval import tiny_config,processor,REFERENCE
from eureka_audio.model import EurekaSDPA
from eureka_s2_singlepass_lora_baseline.model import TrainingModel
from eureka_s2_singlepass_lora_baseline.adapters import AdapterConfig


def tiny_bundle(attention="sdpa", rank=2, wrap=True):
    torch.manual_seed(1234)
    cfg = tiny_config()
    cfg.num_hidden_layers = 28
    cfg.llm_config['num_hidden_layers'] = 28
    cfg.llm_config['_attn_implementation'] = attention
    cfg.audio_encoder_config['dropout'] = .2  # Frozen eval must disable it.
    native = EurekaSDPA(cfg).to(dtype=torch.bfloat16).eval()
    native.backbone.set_attn_implementation(attention)
    adapters = AdapterConfig(rank=rank,alpha=2.*rank)
    wrapped = TrainingModel(native,adapters) if wrap else native
    instance = SimpleNamespace(model=native,processor=processor(),model_dir=REFERENCE)
    report = dict(fixture='real small 28-layer Qwen3, two-layer Whisper/MoE; full tokenizer/native WAV',
        small_files={'fixture':True},shards={'fixture':True},hf_revision='explicit_fixture')
    return wrapped,instance,report


def perturb(wrapped):
    with torch.no_grad():
        for n,p in wrapped.named_parameters():
            if p.requires_grad:
                if n.endswith('.lora_b'):
                    p.normal_(std=.02)
