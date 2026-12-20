"""Standard-library protocol, immutable targets and portable source identities."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
BASE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
SEAL = 'aad84d2552a5508206b95d002426c90037406a513ae16e6d7db98ef851c72a3e'
METADATA_SHA = 'feabf44492e0553e1219e62f094735f79b78a192f9826f943cee856496fdccac'
PUBLISHED_SHA = '8ed28e35aff5cb724bc84d1b2ea1559492e88e9c53abd1439f7e0a397214fea8'
COUNTS = {'RAVDESS': 80, 'JL-Corpus': 384, 'MEAD': 825}
ROWS, STEP = 1289, 3879
MODELS = {
    'cot': dict(package='samsone356m_speech_stage2_cot', schema=203,
        route='samsone356m_speech_stage2_cot_fp32_3epochs_gbs128_v1',
        run='formal_20261217_221829678912941', schedule=list(range(32))),
    'token_gate': dict(package='samsone356m_speech_stage2_l14_28x2_token_gate', schema=204,
        route='samsone356m_speech_stage2_l14_28x2_token_gate_fp32_3epochs_gbs128_v1',
        run='formal_20261218_003639208904676',
        schedule=list(range(13))+list(range(13, 28))*2+list(range(28, 32))),
}
PROTOCOL = dict(version=1, subset='test-emo', rows=ROWS, dtype='float32', batch_size=1,
    seed=1234, eval=True, inference_mode=True, autocast=False, tf32=False,
    prompt='think and respond. answer: ', prompt_tokens=7, audio_tokens=50, prefix_tokens=59,
    sequence_limit=1024, max_new_tokens=965, eos_token_id=0, use_cache=False,
    generation='greedy_argmax_full_prefix_every_token', audio_encoding='once_per_question',
    stop='first_EOS0_or_budget_only', parser='unique_closed_nonempty_answer_v1',
    invalid_reply='empty_string_keep_denominator', gold_in_model=False,
    audio='SoundFile_FP32_per_channel16k_then_native_mono_right_pad480000',
    judge='NOT_RUN', metadata_origin_verified=False, sample_equivalence='NOT_PROVEN')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def identity(path):
    path = Path(path)
    before = path.stat()
    result = dict(bytes=before.st_size, sha256=file_sha(path))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('file changed while hashing: '+str(path))
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.partial')
    with temporary.open('wb') as f:
        f.write(canonical(value)+b'\n'); f.flush(); os.fsync(f.fileno())
    # Windows scanners may briefly hold the replaced file without delete sharing.
    # Production Linux still performs a single atomic rename.
    for attempt in range(21):
        try:
            os.replace(temporary, path)
            break
        except PermissionError:
            if os.name != 'nt' or attempt == 20:
                raise
            time.sleep(.025)


def source_files():
    names = ['samsone_speech_sdeval_generation', 'samsone_stage1',
             'samsone356m_speech_stage2_cot', 'samsone356m_speech_stage2_l14_28x2_token_gate',
             'samsone_speech_stage1_audio', 'samsone_speech_stage1_prepare',
             'samsone356m_speech_stage1_audio_last2', 'aural_data_prepare']
    files = [p for name in names for p in (ROOT/name).rglob('*')
             if p.is_file() and p.suffix in {'.py', '.json', '.sh'} and '__pycache__' not in p.parts
             and p.name not in {'parent_sources.json', 'rm_before.json'}]
    files += [ROOT/n for n in ('prepare_sdeval_test_emo_audio.py', 'audit_sdeval_test_emo.py',
                               'run_samsone_speech_sdeval_generation_3090.sh')]
    return sorted(set(files))


def source_identity():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for p in source_files()}


def parse(argv=None):
    p = argparse.ArgumentParser(description='Two final speech Stage2 checkpoints, sealed SD-Eval emotion generation only')
    p.add_argument('target', choices=['all', *MODELS], nargs='?', default='all')
    p.add_argument('--root', type=Path, default=BASE/'data/SDeval')
    p.add_argument('--prepared-dir', type=Path)
    p.add_argument('--output-root', type=Path, default=BASE/'outputs/RSmol/samsone_speech_sdeval_generation_fp32_step3879_v1')
    p.add_argument('--checkpoint', type=Path, help='single target only; same final route/schema required')
    p.add_argument('--base-checkpoint', type=Path, default=BASE/'models/Samsone/samsone_356m_model_bf16.ckpt')
    p.add_argument('--text-model-dir', type=Path, default=ROOT/'samsone356m_speech_stage2_cot/assets/smollm2-360m')
    p.add_argument('--whisper-dir', type=Path, default=ROOT/'samsone_stage1/assets/whisper-tiny')
    p.add_argument('--check-args', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args(argv)
    if a.check_args and a.preflight_only:
        p.error('choose --check-args or --preflight-only')
    if a.target == 'all' and a.checkpoint:
        p.error('--checkpoint requires one target')
    a.prepared_dir = a.prepared_dir or a.root/'prepared/test_emo_audio_v1'
    return a


def jobs(args):
    result = []
    for name in MODELS if args.target == 'all' else [args.target]:
        j = copy.copy(args); j.model = name
        s = MODELS[name]
        j.checkpoint = args.checkpoint or BASE/'outputs/RSmol'/s['route']/s['run']/'formal/checkpoints/model--step-3879.ckpt'
        j.output_dir = args.output_root/name/s['run']/'step-3879/test-emo'
        result.append(j)
    return result


def serial_args(a):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
