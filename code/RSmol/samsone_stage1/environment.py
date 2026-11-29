"""Exercise the existing environment; never installs or upgrades packages."""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import platform
import sys
import tempfile
import traceback
import wave

from . import audio, common


def check():
    common.offline()
    report = dict(status='FAILED', python=sys.version, platform=platform.platform(),
                  executable=sys.executable, conda_env=__import__('os').environ.get('CONDA_DEFAULT_ENV'),
                  policy='functional_checks_only_no_version_gate_no_install_no_audio_backend_fallback',
                  audio_backend=dict(audio.BACKEND),
                  checks=[], reference_environment=json.loads((common.PACKAGE/'upstream_manifest.json').read_text())['reference_environment'])
    for name in ('numpy', 'torch', 'transformers', 'torchaudio', 'soundfile'):
        item = dict(component=name, status='FAILED')
        try:
            module = importlib.import_module(name)
            item.update(status='PASS', version=getattr(module, '__version__', None),
                        path=getattr(module, '__file__', None))
            if name == 'soundfile':
                item['libsndfile_version'] = module.__libsndfile_version__
        except Exception as exc:
            item.update(error=repr(exc), traceback=traceback.format_exc())
        report['checks'].append(item)
    if any(item['status'] != 'PASS' for item in report['checks']):
        report['action'] = 'Resolve only failed imports/ABI dependencies in the selected environment, then rerun. Nothing was installed.'
        return report
    item = dict(component='soundfile_pcm_decode_and_torchaudio_resample', status='FAILED')
    try:
        import torch
        with tempfile.TemporaryDirectory(prefix='samsone_soundfile_') as temp:
            path = Path(temp)/'probe.wav'
            with wave.open(str(path), 'wb') as stream:
                stream.setnchannels(2)
                stream.setsampwidth(2)
                stream.setframerate(8000)
                stream.writeframes(b'\x00\x00' * 2 * 800)
            waveform = audio.load_audio(path, sample_rate=16000)
            if tuple(waveform.shape) != (2, 1600) or waveform.dtype != torch.float32 or not torch.isfinite(waveform).all():
                raise RuntimeError(f'unexpected audio output: {tuple(waveform.shape)}, {waveform.dtype}')
        item.update(status='PASS', output_shape=[2, 1600], output_dtype='float32')
        report['cuda_available'] = torch.cuda.is_available()
        report['torch_cuda_build'] = torch.version.cuda
    except Exception as exc:
        item.update(error=repr(exc), traceback=traceback.format_exc())
        report['action'] = 'Check the SoundFile/libsndfile decode and torchaudio tensor resample errors. This explicit backend does not use TorchCodec or FFmpeg.'
    report['checks'].append(item)
    report['status'] = 'ENVIRONMENT_READY' if item['status'] == 'PASS' else 'FAILED'
    return report


def main(argv=None):
    p = common.parser(__doc__)
    args = p.parse_args(argv)
    report = check()
    if args.report:
        common.write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False))
    return int(report['status'] != 'ENVIRONMENT_READY')


if __name__ == '__main__':
    raise SystemExit(main())
