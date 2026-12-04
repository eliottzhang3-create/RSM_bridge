"""Dependency-light protocol, identities and CLI paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
REMOTE = Path('/hpc_stor03/sjtu_home/jinwei.zhang')
EOS, PAD, VOCAB, TOKENIZER_SIZE = 151645, 151643, 151936, 151676
TOKENS = {'<|audio_start|>': 151669, '<|audio_end|>': 151670, '<|audio_pad|>': 151675}
SHARED = ['samsone_stage1/__init__.py', 'samsone_stage1/common.py',
          'samsone_stage1/audio.py', 'samsone_stage1/dataset.py',
          'samsone_eval/__init__.py', 'samsone_eval/arguments.py',
          'samsone_eval/data.py', 'samsone_eval/scoring.py',
          'scripts/evaluate_mmau_test_mini_5_10x2_5_mesh_mellow.py',
          'scripts/evaluate_mmar_5_10x2_5_mesh_mellow.py']

def sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temp.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)

def offline():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

def source_files():
    files = [ROOT / p for p in SHARED]
    for name in ('eureka_audio', 'eureka_stage1', 'eureka_eval'):
        files += [p for p in (ROOT / name).rglob('*')
                  if p.is_file() and p.suffix in ('.py', '.json', '.sh')]
    files += [ROOT / f'run_eureka_{name}_3090.sh' for name in ('infer', 'eval')]
    return sorted(set(files))

def source_identity():
    return sha({p.relative_to(ROOT).as_posix(): file_sha(p) for p in source_files()})

def protocol(limit=512):
    from .cache_diagnostics import POLICY
    return dict(schema=2, cache_validation=POLICY, model='Eureka-Audio-Instruct', dtype='bfloat16',
                attention='sdpa_whisper_and_qwen3', batch_size=1, seed=1234, tf32=False,
                audio_decoder='soundfile_libsndfile_float32', sample_rate=16000,
                audio_processing='native_mono_resample_pad1280_numpy_mel_chunk3000_full_recording',
                prompt='fixed_order_a_labels_eureka_native_chat_template', enable_thinking=False,
                do_sample=False, num_beams=1, use_cache=True, repetition_penalty=1.05,
                temperature=1.0, top_p=1.0, top_k=50,
                max_new_tokens=limit, eos_token_id=EOS, pad_token_id=PAD,
                model_vocab_size=VOCAB, tokenizer_size=TOKENIZER_SIZE,
                decode='native_filter_ids_lt_tokenizer_size_skip_special_tokens_no_extra_strip',
                scoring='original_official_scorer_raw_generated_text', training='NOT_IMPLEMENTED')

def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--model-dir', type=Path, default=REMOTE/'models/Eureka')
    for name in ('dataset-dir', 'metadata-json', 'parquet', 'audio-root', 'evaluation-script', 'output-dir'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--max-new-tokens', type=int, choices=(100, 512), default=512)
    p.add_argument('--samples', type=int, default=5)
    p.add_argument('--audio', type=Path)
    p.add_argument('--question')
    p.add_argument('--report', type=Path)
    p.add_argument('--reference-root', type=Path,
                   help='Optional successful Samsone FP32 root containing mmau/ and mmar/. Read-only input comparison.')
    p.add_argument('--check-args', action='store_true')
    return p

def resolve(a, mode):
    task = a.benchmark
    if not 1 <= a.samples <= 20:
        raise ValueError('probe samples must be 1..20')
    if mode == 'eval' and task not in ('mmau', 'mmar'):
        raise ValueError('full eval supports mmau/mmar')
    if task == 'audio':
        if not a.audio or not a.question or not a.question.strip():
            raise ValueError('audio requires --audio and --question')
        if any(getattr(a, name) for name in ('dataset_dir', 'metadata_json', 'parquet', 'audio_root', 'evaluation_script')):
            raise ValueError('audio target does not take benchmark/scorer overrides')
    else:
        if a.audio is not None or a.question is not None:
            raise ValueError('--audio/--question belong to the audio target')
        mmau = task == 'mmau'
        a.dataset_dir = a.dataset_dir or REMOTE/('data/MMAU_test_mini' if mmau else 'data/MMAR')
        a.metadata_json = a.metadata_json or a.dataset_dir/('mmau-test-mini.json' if mmau else 'MMAR-meta.json')
        a.parquet = (a.parquet or a.dataset_dir/'test_mini.parquet') if mmau else None
        a.audio_root = a.audio_root or a.dataset_dir/('test-mini-audios' if mmau else 'mmar-audio')
        a.evaluation_script = a.evaluation_script or a.dataset_dir/('evaluation.py' if mmau else 'code/evaluation.py')
    namespace = f'eureka_instruct_{mode}_bf16_sdpa_t{a.max_new_tokens}_v2'
    a.output_dir = a.output_dir or REMOTE/'outputs/RSmol'/namespace/task
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.expanduser().absolute())
    out, model = a.output_dir.resolve(), a.model_dir.resolve()
    protected = [model] + [getattr(a, n).resolve() for n in ('dataset_dir', 'audio_root') if getattr(a, n)]
    if any(out == p or out.is_relative_to(p) or p.is_relative_to(out) for p in protected):
        raise ValueError('outputs must be separate from model/data directories')
    return a

def printable(a):
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
