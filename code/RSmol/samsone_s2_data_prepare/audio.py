"""Full native decoding plus the existing Samsone CPU waveform transformations."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import tempfile

from mizar_s3_data_prepare.audio import AudioAuditor as NativeAuditor
from samsone_stage1.audio import BACKEND, load_audio


class EnvironmentFailure(RuntimeError):
    """Systemic decoder/input-path faults must not become per-record exclusions."""


def native_augmentations():
    path = Path(__file__).resolve().parents[1] / "samsone_stage1/vendor/samsone/data/preprocessing/audio/augmentation/wav_augmentations.py"
    spec = importlib.util.spec_from_file_location("samsone_s2_wav_augmentations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ToMono(), module.CropOrPad(480000)


class AudioAuditor(NativeAuditor):
    def __init__(self):
        super().__init__()
        import torch
        import torchaudio
        self.torch = torch
        self.checked_formats = set()
        self.mono, self.crop = native_augmentations()
        self.decoder.update(torch=torch.__version__, torchaudio=torchaudio.__version__,
                            backend=dict(BACKEND), device="cpu", model_loaded=False)
        # Exercise real decode, stereo resampling, mono and padding before
        # processing any dataset rows. No CUDA API or model package is imported.
        with tempfile.TemporaryDirectory(prefix="samsone-s2-env-") as temp:
            path = Path(temp) / "probe.wav"
            self.sf.write(str(path), self.np.zeros((800, 2), dtype="float32"), 8000)
            prepared, mask = self.prepare_waveform(path)
            if prepared.shape != (1, 480000) or mask.sum().item() != 1600:
                raise EnvironmentFailure("Samsone CPU input probe failed")
        self.decoder["functional_probe"] = "PASS_stereo8k_to16k_native_mono_rightpad"

    def require_formats(self, paths):
        required = {Path(p).suffix.lower() for p in paths} - self.checked_formats
        if not required:
            return
        available = self.sf.available_formats()
        for suffix, name in ((".mp3", "MP3"), (".flac", "FLAC"), (".ogg", "OGG"), (".wav", "WAV")):
            if suffix in required and name not in available:
                raise EnvironmentFailure(f"libsndfile lacks required {name} decoding; do not filter the dataset with this environment")
        self.checked_formats.update(required)

    def prepare_waveform(self, path):
        with self.torch.no_grad():
            waveform = load_audio(path, sample_rate=16000)
            waveform, mask = self.mono(waveform, self.torch.ones_like(waveform))
            return self.crop(waveform, mask)

    def check(self, path):
        resolved = str(Path(path).resolve(strict=True))
        if resolved in self.cache and "samsone_input" in self.cache[resolved]:
            if self.stat(resolved)[1] != self.cache[resolved]["stat"]:
                raise EnvironmentFailure(f"audio changed during audit: {resolved}")
            return self.cache[resolved]
        try:
            result = super().check(path)
        except ValueError as error:
            if "changed" in str(error):
                raise EnvironmentFailure(str(error)) from error
            raise
        except RuntimeError as error:
            if "system error" in str(error).lower():
                raise EnvironmentFailure(f"libsndfile system I/O failure: {resolved}: {error}") from error
            raise
        try:
            waveform, mask = self.prepare_waveform(resolved)
        except RuntimeError as error:
            # Real tensor/backend/allocator faults need an operator to diagnose;
            # they are not evidence that thousands of source files are corrupt.
            raise EnvironmentFailure(f"Samsone CPU waveform transformation failed: {resolved}: {error}") from error
        if (waveform.device.type != "cpu" or waveform.dtype != self.torch.float32
                or tuple(waveform.shape) != (1, 480000) or not self.torch.isfinite(waveform).all()):
            raise ValueError("invalid Samsone CPU waveform")
        valid = int(mask.sum().item())
        if not 0 < valid <= 480000:
            raise ValueError("invalid Samsone input validity mask")
        result.pop("first20_will_pad", None)
        result.pop("first20_will_crop", None)
        result["samsone_input"] = {"sample_rate": 16000, "shape": [1, 480000], "dtype": "float32",
            "valid_samples": valid, "first30_will_crop": result["duration_seconds"] > 30,
            "right_padding": valid < 480000,
            "waveform_f32_sha256": hashlib.sha256(waveform.contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest(),
            "attention_mask_f32_sha256": hashlib.sha256(mask.contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest()}
        if self.stat(resolved)[1] != result["stat"]:
            raise EnvironmentFailure(f"audio changed during Samsone input audit: {resolved}")
        return result
