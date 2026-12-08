"""Native prompt, GT audit and deterministic recording-group split; no audio hashes."""
from collections import Counter, defaultdict
import json
import random
from pathlib import PurePosixPath
from samsone_stage1 import common
from . import config, arguments, storage, gold


def prompt(question, choices, tokenizer, mapping, normalize):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('empty question')
    if (not isinstance(choices, list) or not 2 <= len(choices) <= 26
            or any(not isinstance(c, str) for c in choices)):
        raise ValueError('invalid original option slots')
    # Exact existing Samsone fixed-order builder. No reply instruction/chat template.
    base = (question.strip()+' '+' '.join(f'{chr(97+i)}) {c.strip()}'
                                         for i, c in enumerate(choices))).strip()
    text = normalize(base)+' answer: '
    ids = tokenizer.encode(text, add_special_tokens=True)
    if not ids or any(i not in mapping or i in tokenizer.all_special_ids for i in ids):
        raise ValueError('prompt contains unavailable/special tokens')
    candidates = []
    for i, c in enumerate(choices):
        if not c.strip():
            candidates.append(None); continue
        candidate = tokenizer.encode(chr(97+i), add_special_tokens=False)
        if (len(candidate) != 1 or candidate[0] not in mapping
                or candidate[0] in tokenizer.all_special_ids):
            raise ValueError('label is not one retained ordinary token')
        candidates.append(mapping[candidate[0]])
    valid = [i for i in candidates if i is not None]
    if len(valid) < 2 or len(set(valid)) != len(valid):
        raise ValueError('invalid/colliding candidate labels')
    readout = config.OFFSET+len(ids)-1
    if readout >= 8192:
        raise ValueError('native context exceeded; no truncation permitted')
    return dict(prompt=base, prompt_normalized=text, prompt_original_ids=ids,
                prompt_ids=[mapping[i] for i in ids], candidate_token_ids=candidates,
                choice_valid_mask=[i is not None for i in candidates], readout=readout)


def split(records):
    """Balance valid-choice counts and total rows, keeping recording paths together."""
    groups = defaultdict(list)
    for r in records:
        groups[r['audio']['path']].append(r)
    if len(groups) < 2:
        raise ValueError('need at least two recording paths for disjoint calibration/evaluation')
    names = list(config.STRATA)
    totals = [sum(r['group'] == g for r in records) for g in names]+[len(records)]
    targets = [[fraction*n for n in totals] for fraction in (.6, .4)]
    counts = [[0]*len(totals) for _ in range(2)]
    items = list(groups.items()); random.Random(config.SEED).shuffle(items)
    items.sort(key=lambda item: -len(item[1]))  # stable shuffled ties
    assignments = {}

    def cost(values):
        return sum((values[s][j]-targets[s][j])**2/max(totals[j], 1)
                   for s in range(2) for j in range(len(totals)))

    for path, rows in items:
        vector = [sum(r['group'] == g for r in rows) for g in names]+[len(rows)]
        alternatives = []
        for s in range(2):
            candidate = [v[:] for v in counts]
            candidate[s] = [x+y for x, y in zip(candidate[s], vector)]
            alternatives.append((cost(candidate), s, candidate))
        _, selected, counts = min(alternatives, key=lambda v: (v[0], v[1]))
        assignments[path] = selected
    if len(set(assignments.values())) != 2:
        raise ValueError('recording-group split is degenerate; inspect data, never split a recording')
    for r in records:
        r['split'] = ('calibration', 'evaluation')[assignments[r['audio']['path']]]
    return {name: dict(rows=sum(r['split'] == name for r in records),
                       recordings=len({r['audio']['path'] for r in records if r['split'] == name}),
                       groups=dict(Counter(r['group'] for r in records if r['split'] == name)),
                       ids=[r['id'] for r in records if r['split'] == name])
            for name in ('calibration', 'evaluation')}


def verify(manifest):
    storage.verify(manifest)
    if manifest['protocol'] != config.protocol():
        raise ValueError('input protocol differs')
    rows = manifest['records']
    if ([r['index'] for r in rows] != list(range(len(rows)))
            or len({r['id'] for r in rows}) != len(rows) or not rows):
        raise ValueError('input inventory/order differs')
    paths = defaultdict(set)
    for r in rows:
        if r['record_sha256'] != common.sha({k: v for k, v in r.items() if k != 'record_sha256'}):
            raise ValueError('record checksum differs')
        relative(r['audio']['path'])
        valid_count = sum(bool(c.strip()) for c in r['choices'])
        if (r['choice_count'] != valid_count or r['slot_count'] != len(r['choices'])
                or r['group'] != f'{valid_count}_options' or r['group'] not in config.STRATA):
            raise ValueError('choice-count stratum differs')
        paths[r['audio']['path']].add(r['split'])
    if any(len(s) != 1 for s in paths.values()) or {r['split'] for r in rows} != {'calibration', 'evaluation'}:
        raise ValueError('split overlap/degeneracy')
    for name in ('calibration', 'evaluation'):
        if manifest['split'][name]['ids'] != [r['id'] for r in rows if r['split'] == name]:
            raise ValueError('split manifest IDs differ')
    return manifest


def relative(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('audio_path must be a nonempty relative POSIX path')
    path = PurePosixPath(value.strip())
    if (path.is_absolute() or not path.parts or '..' in path.parts
            or '\\' in value or ':' in value):
        raise ValueError('audio_path must stay below the ADQA dataset root')
    return path.as_posix()


def resolve_audio(a, value):
    root = a.dataset_dir.resolve()
    path = (root/relative(value)).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size <= 0:
        raise ValueError(f'ADQA audio missing/empty/outside dataset root: {value}')
    return path, path.relative_to(root).as_posix()


def runtime_record(a, record):
    """Transient actual mount path; no absolute audio path persists in the manifest."""
    path, key = resolve_audio(a, record['audio']['path'])
    if key != record['audio']['path']:
        raise ValueError('canonical recording identity changed')
    return dict(record, audio={'path': str(path)})


def read_source(a):
    """Metadata plus existence/size checks only; no audio decoding/content hashes."""
    before = common.file_sha(a.metadata_json)
    rows, ids, audio_keys = [], set(), []
    with a.metadata_json.open('r', encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError('JSONL line must be an object')
                for key in ('id', 'question_text'):
                    if not isinstance(row.get(key), str) or not row[key].strip():
                        raise ValueError('nonempty string required: '+key)
                if row['id'] in ids:
                    raise ValueError('duplicate question ID')
                choices = row.get('multi_choice')
                if (not isinstance(choices, list) or not 2 <= len(choices) <= 5
                        or any(not isinstance(c, str) for c in choices)):
                    raise ValueError('multi_choice requires 2..5 original string slots')
                json.dumps(row, allow_nan=False)
                _, key = resolve_audio(a, row.get('audio_path'))
                rows.append(row); ids.add(row['id']); audio_keys.append(key)
            except Exception as exc:
                raise ValueError(f'ADQA metadata line {line_number}: {exc}') from exc
    if len(rows) != config.SOURCE_ROWS:
        raise ValueError(f'complete ADQA eval requires {config.SOURCE_ROWS} source rows; got {len(rows)}')
    if common.file_sha(a.metadata_json) != before:
        raise ValueError('ADQA metadata changed while reading')
    return rows, audio_keys, before


def ensure(a):
    rows, audio_keys, metadata_sha = read_source(a)
    retained, audit = gold.audit_rows(rows)
    common.offline(); common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone356m_eval.model import validate_assets
    assets = validate_assets(a)
    tokenizer = AutoTokenizer.from_pretrained(a.text_model_dir, local_files_only=True)
    mapping = {int(v): int(k) for k, v in storage.read(common.PACKAGE/'prune_map.json').items()}
    records = []
    for source_index, row, target in retained:
        choices = row['multi_choice']
        count = sum(bool(c.strip()) for c in choices)
        r = dict(index=len(records), source_index=source_index, id=str(row['id']),
                 source_line=source_index+1, group=f'{count}_options', choice_count=count,
                 slot_count=len(choices), question=row['question_text'], choices=choices,
                 gold_index=target, original_record=row, audio={'path': audio_keys[source_index]})
        r.update(prompt(r['question'], r['choices'], tokenizer, mapping, Samsone356M._normalise_prompt))
        if not r['choice_valid_mask'][target]:
            raise ValueError('gold maps to empty option')
        records.append(r)
        if len(records) % 250 == 0:
            print(json.dumps(dict(event='SPECIALIST_PREPARE', rows=len(records))), flush=True)
    partition = split(records)
    for r in records:
        r['record_sha256'] = common.sha(r)
    body = dict(schema=config.NAME+'_inputs_v1', protocol=config.protocol(), records=records,
                dataset_root=config.canonical(a.dataset_dir),
                split=partition, gold_audit=audit,
                source_audit=dict(dataset='Harland/ADQA-Bench', split='eval', source_rows=len(rows),
                    unique_ids=len({r['id'] for r in rows}), unique_audio_paths=len(set(audio_keys)),
                    slot_count_histogram=dict(Counter(str(len(r['multi_choice'])) for r in rows)),
                    retained_choice_count_histogram=dict(Counter(str(r['choice_count']) for r in records)),
                    order='JSONL_physical_order', audio_decoded=False, audio_content_hashed=False),
                tokenizer=assets['tokenizer'], tokenizer_backend_sha256=assets['tokenizer_backend_sha256'],
                sources={str(a.metadata_json): metadata_sha})
    if common.file_sha(a.metadata_json) != metadata_sha:
        raise ValueError('ADQA metadata changed during token preparation')
    manifest = json.loads(json.dumps(storage.sealed(body), allow_nan=False))
    verify(manifest)
    with storage.lock(a.manifest.parent):
        storage.freeze(a.manifest, manifest)
    return manifest


def main(argv=None):
    a = arguments.parse(argv)
    manifest = ensure(a)
    print(json.dumps(dict(status='PREPARED', rows=len(manifest['records']), split=manifest['split'],
                          manifest=str(a.manifest)), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
