"""Functional CPU checks in the selected environment; no package installation."""
import importlib
import importlib.metadata
import platform
import sys
import tempfile
import traceback
from pathlib import Path
from . import common

def check():
    common.offline()
    versions = {}
    for name in ('torch', 'torchaudio', 'transformers', 'tokenizers', 'huggingface-hub',
                 'safetensors', 'soundfile', 'numpy', 'pyarrow', 'torchvision', 'loguru', 'librosa'):
        versions[name] = importlib.metadata.version(name)
    import torch
    from transformers import Qwen3ForCausalLM, Qwen3OmniMoeProcessor
    import soundfile as sf
    import numpy as np
    from .audio import load_audio
    from .upstream.official_audio import convert_audio
    from .inputs import NativeInputs
    with tempfile.TemporaryDirectory(prefix='eureka_env_') as folder:
        path = Path(folder)/'pcm.wav'
        sf.write(str(path), np.zeros((800, 2), dtype=np.float32), 8000, subtype='PCM_16')
        wav, rate = load_audio(path)
        out = convert_audio(wav, rate, 16000, 1)
        if out.shape != (1, 1600) or not torch.isfinite(out).all():
            raise ValueError('SoundFile/native mono/resample check failed')
    return dict(status='ENVIRONMENT_READY', python=sys.version, executable=sys.executable,
                libc=platform.libc_ver(), versions=versions, libsndfile=sf.__libsndfile_version__,
                torch_cuda_build=torch.version.cuda, audio_probe_shape=list(out.shape))

def preflight(args):
    try:
        from . import assets
        return dict(status='READY_FOR_GPU', environment=check(), assets=assets.check(args.model_dir))
    except Exception as exc:
        return dict(status='FAILED', error=repr(exc), traceback=traceback.format_exc())
