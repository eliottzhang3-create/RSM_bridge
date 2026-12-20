"""Fixed generation targets and standard-library CLI options."""
import argparse
from pathlib import Path
from urllib.parse import urlsplit
from . import common as io

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
BASE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
MODELS = {
    'cot': dict(run='formal_20261217_221829678912941', schema=203,
        route='samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1'),
    'token_gate': dict(run='formal_20261218_003639208904676', schema=204,
        route='samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1'),
}
ROWS = 1289
COUNTS = {'RAVDESS': 80, 'JL-Corpus': 384, 'MEAD': 825}
SEAL = 'aad84d2552a5508206b95d002426c90037406a513ae16e6d7db98ef851c72a3e'
METADATA_SHA = 'feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac'


def parse(argv=None):
    p = argparse.ArgumentParser(description='CPU-only urllib SD-Eval emotion judge; no SDK/models/audio/GPU')
    p.add_argument('mode', choices=['check', 'pilot', 'judge', 'summarize'], nargs='?', default='check')
    p.add_argument('target', choices=['all', *MODELS], nargs='?', default='all')
    p.add_argument('--generation-root', type=Path, default=BASE/'outputs/RSmol/samsone_speech_sdeval_generation_fp32_step3879_v1')
    p.add_argument('--prepared-dir', type=Path, default=BASE/'data/SDeval/prepared/test_emo_audio_v1')
    p.add_argument('--output-root', type=Path, default=BASE/'outputs/RSmol/sdeval_judge_gpt4o_step3879_v1')
    p.add_argument('--base-url', default='https://api.xi-ai.cn/v1')
    p.add_argument('--model', default='gpt-4o')
    p.add_argument('--expected-response-model', default='gpt-4o-2024-11-20')
    p.add_argument('--timeout', type=float, default=60.)
    p.add_argument('--max-attempts', type=int, default=3)
    p.add_argument('--min-interval', type=float, default=.5)
    p.add_argument('--retry-failed', action='store_true', help='explicitly allow new paid attempts for previously failed/ambiguous requests')
    p.add_argument('--check-args', action='store_true', help='stdlib preview; no inputs/key/network/output access')
    a = p.parse_args(argv)
    parsed = urlsplit(a.base_url)
    if (parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password
            or parsed.query or parsed.fragment or any(ch.isspace() for ch in a.base_url)):
        p.error('--base-url requires HTTPS without credentials/query/fragment/whitespace')
    a.base_url = a.base_url.rstrip('/')
    if not 1 <= a.timeout <= 300 or not 1 <= a.max_attempts <= 5 or not 0 <= a.min_interval <= 30:
        p.error('timeout1..300, max-attempts1..5, min-interval0..30 required')
    if a.mode == 'summarize' and a.target != 'all':
        p.error('summarize requires both models: target all')
    return a


def names(args):
    return list(MODELS) if args.target == 'all' else [args.target]


def generation_dir(args, model):
    return args.generation_root/model/MODELS[model]['run']/'step-3879/test-emo'


def output_dir(args, model):
    return args.output_root/model/MODELS[model]['run']/'step-3879/test-emo'


def source_identity():
    paths = [*PACKAGE.glob('*.py'), *PACKAGE.joinpath('official').glob('*'), ROOT/'judge_sdeval_test_emo.py',
        ROOT/'samsone_speech_sdeval_generation/__init__.py',
        ROOT/'samsone_speech_sdeval_generation/config.py', ROOT/'samsone_speech_sdeval_generation/storage.py']
    return {p.relative_to(ROOT).as_posix(): io.bytes_sha(p.read_bytes().replace(b'\r\n', b'\n'))
            for p in sorted(paths) if p.is_file()}


def printable(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
