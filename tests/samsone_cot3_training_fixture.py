"""Explicit tiny native encoder/30-layer decoder fixtures; official tokenizer."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from samsone_stage1 import common
common.vendor()
from samsone_cot3_l11_25x4_lora import model, data
def tokenizer_files(folder):
    from transformers import PreTrainedTokenizerFast
    source = Path(json.loads((common.PACKAGE / "upstream_manifest.json").read_text())["local_reference"])
    file = source / "android/app/src/main/assets/tokenizer.json"
    definition = json.loads(file.read_text())
    tok = PreTrainedTokenizerFast(tokenizer_file=str(file), bos_token="<|endoftext|>",
        eos_token="<|endoftext|>", unk_token="<|endoftext|>",
        additional_special_tokens=[t["content"] for t in definition["added_tokens"] if t["special"]],
        clean_up_tokenization_spaces=False)
    tok.save_pretrained(folder)
    return data.native_tokenizer(folder)


def tiny_bundle(text_dir):
    from transformers import LlamaConfig, LlamaForCausalLM
    from samsone.models.multimodal.audio_lm import AudioLM
    from samsone.models.text.lm import HuggingFaceLM, GenerationConfig
    from samsone.models.projectors import NonLinearProjector
    from samsone.data.preprocessing.audio.augmentation.wav_augmentations import ToMono, CropOrPad
    torch.manual_seed(1234)
    config = LlamaConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=30, vocab_size=34111,
        num_attention_heads=2, num_key_value_heads=1, bos_token_id=0, eos_token_id=0, pad_token_id=0,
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
    native = AudioLM(Encoder(), NonLinearProjector(384, 16), text)
    wrapped = model.TrainingModel(native)
    instance = SimpleNamespace(model=native, to_mono=ToMono(), crop_or_pad=CropOrPad(480000),
                               feature_extractor=Features())
    return wrapped, instance, {"fixture": "width16 native30 LM, tiny encoder/features; full real tokenizer"}


