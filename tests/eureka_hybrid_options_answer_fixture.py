"""Explicit small Qwen3-28/Whisper2/MoE fixture with real Eureka tokenizer/WAV."""
from types import SimpleNamespace
import torch
from test_eureka_eval import tiny_config,processor,REFERENCE
from eureka_audio.model import EurekaSDPA
from eureka_s2_l9_15attn2_l18_26x2_options_answer.model import TrainingModel
from eureka_s2_l9_15attn2_l18_26x2_options_answer.adapters import AdapterConfig


def tiny_bundle(attention='sdpa',rank=2,wrap=True):
    torch.manual_seed(1234)
    cfg = tiny_config()
    cfg.num_hidden_layers = cfg.llm_config['num_hidden_layers'] = 28
    cfg.audio_encoder_config['dropout'] = .2
    native = EurekaSDPA(cfg).to(torch.bfloat16).eval()
    native.backbone.set_attn_implementation(attention)
    ac = AdapterConfig(primary_rank=rank,primary_alpha=2.*rank,
        inner_rank=rank,inner_alpha=2.*rank,outer_rank=rank,outer_alpha=2.*rank)
    wrapped = TrainingModel(native,ac) if wrap else native
    instance = SimpleNamespace(model=native,processor=processor(),model_dir=REFERENCE)
    return wrapped,instance,dict(fixture='real small Qwen3-28/Whisper2/MoE, full tokenizer and WAV',
        small_files={'fixture':True},shards={'fixture':True},hf_revision='explicit_fixture')


def perturb(model):
    with torch.no_grad():
        for n,p in model.named_parameters():
            if p.requires_grad:
                if n.endswith('.lora_b'):p.normal_(std=.03)
                elif 'inner_gate_logits' in n:p.fill_(-.7)
                elif 'step_embedding' in n:p.normal_(std=.01)
