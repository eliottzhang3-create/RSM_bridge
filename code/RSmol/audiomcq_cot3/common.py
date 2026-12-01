"""Standard-library configuration, identities, locks and durable writes."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
DATA = REMOTE / 'data/AudioMCQ/datasets'
OUTPUT = REMOTE / 'outputs/RSmol/audiomcq_cot3_v1'
MODEL = REMOTE / 'models/Qwen4B'
TOKENIZER = REMOTE / 'models/SmolLM2'
SOURCES = ('AudioCaps', 'Clotho', 'CompA-R', 'LP-MusicCaps-MTT', 'MusicCaps', 'SpeechCraft', 'TACOS')
STAGES = ('question_analysis', 'audio_description_1', 'audio_description_2')
AUDIT_FORMAT = 'audiomcq_cot3_source_audit_v2'
PILOT_FORMAT = 'audiomcq_cot3_qwen35_pilot20_v1'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def reject_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def parse_json(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)


def read_json(path):
    return parse_json(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def append_json(path, value):
    with Path(path).open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def stamp(path):
    s = Path(path).stat()
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def seal(value):
    return dict(value, sha256=digest(value))


def unseal(value):
    body = {k: v for k, v in value.items() if k != 'sha256'}
    if value.get('sha256') != digest(body):
        raise ValueError('checksum mismatch')
    return body


def source_identity():
    paths = [*PACKAGE.glob('*.py'), *PACKAGE.glob('*.sh'), PACKAGE / 'prompt.txt',
             ROOT / 'samsone_stage1/prune_map.json', ROOT / 'samsone_stage1/upstream_manifest.json']
    return digest({p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b'\r\n', b'\n')).hexdigest() for p in sorted(paths)})


def offline():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError:
        raise RuntimeError('busy lock; verify the owner process before manual intervention: ' + str(path)) from None
    try:
        yield
    finally:
        path.rmdir()


def printable(args):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
