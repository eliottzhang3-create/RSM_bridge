"""Explicit tiny native encoder/32-layer decoder fixtures; official tokenizer."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from samsone_stage1 import common
common.vendor()
from samsone356m_cot3_l14_25x4_lora import model, data
def tokenizer_files(folder):
    import shutil
    from samsone356m_cot3_l14_25x4_lora.contract import PACKAGE
    folder.mkdir()
    for path in (PACKAGE/'assets/smollm2-360m').glob('*.json'):
        shutil.copyfile(path,folder/path.name)
    return data.native_tokenizer(folder)


def tiny_bundle(text_dir, width=16, layers=32, wrap=True):
    from transformers import LlamaConfig, LlamaForCausalLM
    from samsone.models.multimodal.audio_lm import AudioLM
    from samsone.models.text.lm import HuggingFaceLM, GenerationConfig
    from samsone.models.projectors import NonLinearProjector
    from samsone.data.preprocessing.audio.augmentation.wav_augmentations import ToMono, CropOrPad
    torch.manual_seed(1234)
    config = LlamaConfig(hidden_size=width, intermediate_size=2560 if width==960 else 32, num_hidden_layers=layers, vocab_size=34111,
        num_attention_heads=15 if width==960 else 2, num_key_value_heads=5 if width==960 else 1, bos_token_id=0, eos_token_id=0, pad_token_id=0,
        tie_word_embeddings=True, use_cache=True)
    config._attn_implementation = "sdpa"
    lm = LlamaForCausalLM(config)
    text = HuggingFaceLM.__new__(HuggingFaceLM)
    torch.nn.Module.__init__(text)
    text.model, text.embedding_layer = lm, lm.get_input_embeddings()
    text.tokenizer, text.generation_config = data.native_tokenizer(text_dir), GenerationConfig()
    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(384))
        def forward(self, features):
            x = features["input_features"] * self.weight
            return x, torch.ones(x.shape[:2], device=x.device)
    class Features:
        def __call__(self, wave, mask):
            # Explicit small feature/encoder fixture; real SoundFile/resample/
            # mono/crop and the entire native projector+30-block LM execute.
            return {"input_features": wave.mean().expand(1, 50, 384).clone() + .1}
    native = AudioLM(Encoder(), NonLinearProjector(384, width), text)
    wrapped = model.TrainingModel(native) if wrap else native
    instance = SimpleNamespace(model=native, to_mono=ToMono(), crop_or_pad=CropOrPad(480000),
                               feature_extractor=Features())
    return wrapped, instance, {"fixture": "explicit small native32 LM, tiny encoder/features; full real tokenizer"}


