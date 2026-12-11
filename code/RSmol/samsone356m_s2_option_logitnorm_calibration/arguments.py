"""Explicit phase-one arguments; no training, radius selection, or installations."""
import argparse
from pathlib import Path
from . import contract


def parse(argv=None, mode='submit'):
    p = argparse.ArgumentParser(description='Released Samsone356M fresh-gate 1000-training-question radius calibration only')
    p.add_argument('--output-dir', type=Path, default=contract.DEFAULT_OUTPUT)
    if mode in ('run', 'worker'):
        p.add_argument('--config', type=Path, required=True)
    elif mode == 'submit':
        p.add_argument('--checkpoint', type=Path, default=contract.DEFAULT_CHECKPOINT)
        p.add_argument('--data-dir', type=Path, default=contract.DEFAULT_DATA)
        p.add_argument('--text-model-dir', type=Path, default=contract.DEFAULT_TEXT)
        p.add_argument('--whisper-dir', type=Path, default=contract.DEFAULT_WHISPER)
        p.add_argument('--check-args', action='store_true')
        p.add_argument('--preflight-only', action='store_true')
    elif mode != 'analyze':
        raise ValueError('unknown phase-one mode')
    a = p.parse_args(argv)
    for name, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, name, value.expanduser().absolute())
    return a


def printable(a):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}


def from_config(value):
    from types import SimpleNamespace
    return SimpleNamespace(**{k: Path(v) for k, v in value['arguments'].items()})


def asset_arguments(a):
    return {k: str(getattr(a, k)) for k in
            ('checkpoint', 'data_dir', 'text_model_dir', 'whisper_dir', 'output_dir')}
