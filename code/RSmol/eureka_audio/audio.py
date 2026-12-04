"""Explicit SoundFile decode; remaining computations are pinned upstream."""
import io
from pathlib import Path
from . import common

def load_audio(path):
    import numpy as np
    import soundfile as sf
    import torch
    source = io.BytesIO(path) if isinstance(path, bytes) else str(path)
    data, sr = sf.read(source, dtype='float32', always_2d=True)
    if sr <= 0 or not all(data.shape) or not np.isfinite(data).all():
        raise ValueError('empty, invalid-rate or nonfinite audio')
    return torch.from_numpy(np.ascontiguousarray(data.T)), sr

def digest_tensor(tensor):
    import hashlib
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()

def process(path, mel_filter):
    import numpy as np
    from .upstream import official_audio as native
    wav, sr = load_audio(path)
    before = dict(source_rate=sr, source_channels=wav.shape[0], source_samples=wav.shape[1])
    wav = native.convert_audio(wav, sr, native.SAMPLE_RATE, 1)
    unpadded = wav.shape[-1]
    arr = native.pad_dim_to_multiple_of_1280(wav.numpy()).squeeze(0)
    if not np.isfinite(arr).all() or not len(arr):
        raise ValueError('invalid converted waveform')
    mel = native.audio_to_mel(arr, str(mel_filter))
    if mel.shape != (128, len(arr)//160) or not np.isfinite(mel).all():
        raise ValueError('native mel shape/value mismatch')
    before.update(resampled_samples=unpadded, padded_samples=len(arr), audio_tokens=len(arr)//1280,
                  waveform_sha256=__import__('hashlib').sha256(arr.tobytes()).hexdigest(),
                  mel_sha256=__import__('hashlib').sha256(mel.tobytes()).hexdigest())
    return mel, len(arr)//1280, before
