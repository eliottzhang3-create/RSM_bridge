"""Dependency-light configuration and durable stage-one reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .audio import BACKEND

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
WHISPER_CONFIG_DIR = PACKAGE/'assets/whisper-tiny'
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
NAMESPACE = 'samsone134m_stage1_fp32_v1'


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def offline():
    # Set before importing Transformers or the vendored package.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


def vendor():
    path = PACKAGE / 'vendor'
    existing = sys.modules.get('samsone')
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(path):
        raise RuntimeError('another samsone package is already imported; start a fresh process')
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    import samsone
    if not Path(samsone.__file__).resolve().is_relative_to(path):
        raise RuntimeError('Samsone import did not resolve to the isolated vendor')


def source_identity():
    paths = sorted(p for p in PACKAGE.rglob('*')
                   if p.is_file() and p.suffix in ('.py', '.json', '.sh'))
    return sha({p.relative_to(PACKAGE).as_posix(): file_sha(p) for p in paths})


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--checkpoint', type=Path, default=REMOTE/'models/Samsone/samsone_134m_model_bf16.ckpt')
    p.add_argument('--text-model-dir', default=str(REMOTE/'models/SmolLM2'))
    p.add_argument('--whisper-dir', default=str(WHISPER_CONFIG_DIR),
                   help='Defaults to bundled official Whisper configs. Overrides use a local directory or cached HF ID; never downloads.')
    p.add_argument('--report', type=Path)
    return p


def validate_whisper_reference(reference):
    path = Path(reference).expanduser()
    if not path.is_absolute() and not path.exists():
        return  # Hugging Face IDs remain supported through the offline cache.
    missing = [name for name in ('config.json', 'preprocessor_config.json')
               if not (path/name).is_file()]
    if missing:
        raise FileNotFoundError(
            f'Whisper configuration directory {str(path)!r} is missing {missing}. '
            'Omit --whisper-dir to use the official configs bundled with this code, '
            'or supply a directory containing both JSON files. No Whisper weights are needed.')


def add_probe_args(p):
    p.add_argument('--benchmark', choices=('mmau', 'mmar'), default='mmau')
    p.add_argument('--dataset-dir', type=Path)
    p.add_argument('--metadata-json', type=Path)
    p.add_argument('--parquet', type=Path)
    p.add_argument('--audio-root', type=Path)
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--samples', type=int, default=5)
    p.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    p.add_argument('--check-args', action='store_true')


def resolve(args):
    if not 1 <= args.samples <= 20:
        raise ValueError('stage one allows 1..20 samples; no full benchmark or training here')
    mmau = args.benchmark == 'mmau'
    args.dataset_dir = args.dataset_dir or REMOTE/('data/MMAU_test_mini' if mmau else 'data/MMAR')
    args.metadata_json = args.metadata_json or args.dataset_dir/('mmau-test-mini.json' if mmau else 'MMAR-meta.json')
    args.parquet = (args.parquet or args.dataset_dir/'test_mini.parquet') if mmau else None
    args.audio_root = args.audio_root or args.dataset_dir/('test-mini-audios' if mmau else 'mmar-audio')
    args.output_dir = args.output_dir or REMOTE/'outputs/RSmol'/NAMESPACE/args.dtype/args.benchmark
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.expanduser().absolute())
    return args


def printable(args):
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()}


def protocol(dtype='float32'):
    return dict(model='Samsone134M', dtype=dtype, sample_rate=16000,
                audio_backend=dict(BACKEND),
                audio_samples=480000, crop='first30s_or_right_zero_pad', audio_tokens=50,
                sep='learned_checkpoint_vector_before_and_after_audio',
                prompt='fixed_order_choices_then_native_normalization_then_space_answer_colon_space',
                prompt_eos_appended=False, fixed_prompt_length=None,
                generation='native_hf_generate', do_sample=False, num_beams=1,
                use_cache='native_config_true', max_new_tokens=100,
                decode_skip_special_tokens=True, public_api_strip=True,
                official_scoring='NOT_RUN_STAGE1', training='NOT_IMPLEMENTED_STAGE1')
