"""Explicit SoundFile decoding and tensor resampling for Samsone inputs."""
from __future__ import annotations

BACKEND = dict(decoder='soundfile_libsndfile', decode_dtype='float32',
               resampler='torchaudio.functional.resample',
               resampling_method='sinc_interp_hann', lowpass_filter_width=6, rolloff=0.99,
               ordering='decode_then_resample_each_channel_then_native_mono_crop_pad')


def load_audio(path, *, sample_rate=16000):
    """Return CPU float32 [channels, time] at the requested rate, before mono/crop."""
    import numpy as np
    import soundfile as sf
    import torch
    from torchaudio.functional import resample

    samples, source_rate = sf.read(str(path), dtype='float32', always_2d=True)
    if source_rate <= 0 or sample_rate <= 0:
        raise ValueError(f'invalid audio sample rate: source={source_rate}, target={sample_rate}')
    if samples.ndim != 2 or not all(samples.shape) or not np.isfinite(samples).all():
        raise ValueError(f'audio is empty or nonfinite: {path}')
    waveform = torch.from_numpy(np.ascontiguousarray(samples.T))
    if source_rate != sample_rate:
        waveform = resample(waveform, orig_freq=source_rate, new_freq=sample_rate,
                            resampling_method=BACKEND['resampling_method'],
                            lowpass_filter_width=BACKEND['lowpass_filter_width'],
                            rolloff=BACKEND['rolloff'])
    if waveform.dtype != torch.float32 or not torch.isfinite(waveform).all():
        raise ValueError(f'invalid resampled audio: {path}')
    return waveform.contiguous()
