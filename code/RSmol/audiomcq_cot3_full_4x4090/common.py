"""Full-run identities and immutable batch records; no ML imports."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import threading

from audiomcq_cot3 import audit, common as base

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent
OUTPUT = base.REMOTE / 'outputs/RSmol/audiomcq_cot3_full_4x4090_v1'
FORMAT = 'audiomcq_cot3_full_4x4090_v1'
WORLD = 4
FINAL_FILES = ('manifest.jsonl', 'results.jsonl', 'failed.jsonl', 'review_sample.jsonl',
               'preview.md', 'generation_report.json', 'raw_catalog.jsonl')
RESERVED = {'cot_steps', 'cot3_status', 'removed_final_sentence', 'origin', 'raw_reference', 'error'}


@lru_cache(maxsize=1)
def system_prompt():
    return (base.PACKAGE / 'prompt.txt').read_text(encoding='utf-8')


def messages(row, repair_error=None):
    source = {key: row[key] for key in ('question', 'choices', 'unstructured_cot')}
    example = dict(removed_final_sentence='', steps=[dict(stage=s, text='...') for s in base.STAGES])
    content = ('INPUT JSON\n' + json.dumps(source, ensure_ascii=False) + '\n\nOUTPUT FORMAT\n' +
               json.dumps(example, ensure_ascii=False))
    if repair_error:
        content += '\n\nThe previous output was invalid: ' + repair_error + '. Return a complete valid JSON object.'
    return [dict(role='system', content=system_prompt()), dict(role='user', content=content)]


def identity():
    return base.digest(dict(base=base.source_identity(), files={p.name: hashlib.sha256(
        p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for p in sorted(PACKAGE.iterdir()) if p.suffix in ('.py', '.sh')}))


def data_identity(manifest):
    return base.digest(dict(policy=manifest['filter_policy'], eligible=manifest['eligible_rows'],
                            sources=[{k: s[k] for k in ('filename', 'bytes', 'sha256', 'rows', 'valid_rows', 'filtered_rows')}
                                     for s in manifest['sources']]))


def inventory(path):
    path = Path(path)
    return dict(bytes=path.stat().st_size, sha256=base.file_sha(path))


def sync_directory(path):
    if os.name != 'nt':
        descriptor = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_json(path, value):
    base.write_json(path, value)
    sync_directory(Path(path).parent)


@contextmanager
def termination_guard():
    """Allow normal parent SIGTERM to unwind the worker's durable-write/lock scopes."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)
    def stop(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def rank_dir(run, rank):
    return Path(run) / f'rank_{rank:02d}'


def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield base.parse_json(line)


class JsonWriter:
    """Publish a stream only after a complete flush/fsync; failed temp stays visible."""
    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temp = self.path.with_name(self.path.name + f'.{os.getpid()}.tmp')
        self.stream = self.temp.open('w', encoding='utf-8', newline='\n')
        return self

    def write(self, value):
        self.stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')

    def __exit__(self, kind, value, tb):
        try:
            self.stream.flush()
            os.fsync(self.stream.fileno())
        finally:
            self.stream.close()
        if kind is None:
            os.replace(self.temp, self.path)
            sync_directory(self.path.parent)


class SourceReader:
    def __init__(self, data_dir):
        self.directory = Path(data_dir)
        self.stack = ExitStack()
        self.streams = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def read(self, task):
        entry = task['source']
        source = entry['source_dataset']
        if source not in base.SOURCES or entry['filename'] != f'AudioMCQ_{source}.jsonl' or entry['status'] != 'VALID':
            raise ValueError('invalid source task')
        if source not in self.streams:
            self.streams[source] = self.stack.enter_context((self.directory / entry['filename']).open('rb'))
        stream = self.streams[source]
        stream.seek(entry['offset'])
        raw = stream.read(entry['length'])
        if hashlib.sha256(raw).hexdigest() != entry['line_sha256']:
            raise ValueError('raw source changed: ' + entry['sample_key'])
        row = base.parse_json(raw.decode('utf-8'))
        audit.validate(row, source)
        if row['id'] != entry['id'] or RESERVED.intersection(row):
            raise ValueError('source ID changed or reserved output field already exists')
        return row


def load_run(run, check_assets=False):
    run = Path(run)
    config = base.read_json(run / 'run_config.json')
    body = base.unseal(config)
    prepared = base.read_json(run / 'prepared.json')
    base.unseal(prepared)
    if (body['format'] != FORMAT or body.get('world_size') != WORLD or
            len(prepared.get('tasks', [])) != WORLD or body['source_identity'] != identity() or
            prepared['run_sha256'] != config['sha256']):
        raise ValueError('run code/config/preparation identity changed; use a new run directory')
    for rank, expected in enumerate(prepared['tasks']):
        if inventory(rank_dir(run, rank) / 'tasks.jsonl') != expected['artifact']:
            raise ValueError('prepared task file changed')
    if inventory(run / 'prompt.txt') != prepared['prompt_artifact']:
        raise ValueError('frozen prompt changed')
    if inventory(run / 'preparation_report.json') != prepared['preparation_report_artifact']:
        raise ValueError('CPU preparation report changed')
    if check_assets:
        from audiomcq_cot3 import environment
        if environment.model_inventory(Path(body['model_dir'])) != body['model_inventory']:
            raise ValueError('model inventory changed')
        for name, expected in body['tokenizer_identity'].items():
            parent = (ROOT / 'samsone_stage1') if name in ('prune_map.json', 'upstream_manifest.json') else Path(body['tokenizer_dir'])
            if base.file_sha(parent / name) != expected:
                raise ValueError('Samsone tokenizer asset changed: ' + name)
    return config, prepared


def load_final(run, check_raw=False):
    """Verify a sealed prior run without requiring its historical source revision."""
    run = Path(run)
    seal = base.read_json(run / 'manifest.seal.json')
    base.unseal(seal)
    config = base.read_json(run / 'run_config.json')
    base.unseal(config)
    if seal['run_sha256'] != config['sha256'] or seal['status'] not in ('FULL_PASS', 'COMPLETED_WITH_FAILURES'):
        raise ValueError('prior run is not a completed sealed generation')
    for name in FINAL_FILES:
        if inventory(run / name) != seal['artifacts'][name]:
            raise ValueError('sealed output changed: ' + name)
    if check_raw:
        for entry in lines(run / 'raw_catalog.jsonl'):
            path = Path(entry['path'])
            if path.is_absolute() or '..' in path.parts or inventory(run / path) != entry['artifact']:
                raise ValueError('sealed raw generation batch changed')
    return seal, config


def verify_ancestry(config, check_raw=False):
    visited = set()
    while config.get('parent'):
        reference = config['parent']
        path = Path(reference['path']).resolve()
        if path in visited:
            raise ValueError('cyclic repair parent chain')
        visited.add(path)
        seal, parent = load_final(path, check_raw=check_raw)
        if (seal['sha256'] != reference['seal_sha256'] or parent['sha256'] != reference['run_sha256'] or
                parent['data_identity'] != config['data_identity']):
            raise ValueError('repair ancestor identity changed')
        config = parent


def batches(tasks, size, window=256):
    for offset in range(0, len(tasks), window):
        group = sorted(tasks[offset:offset + window], key=lambda t: (t['input_tokens'], t['eligible_index']))
        for start in range(0, len(group), size):
            yield group[start:start + size]


def batch_paths(directory):
    directory = Path(directory)
    if not directory.exists():
        return []
    paths = sorted(directory.glob('*.json'))
    if any(not re.fullmatch(r'batch_\d{8}\.json', p.name) for p in paths):
        raise ValueError('unknown file in immutable batch directory')
    return paths
