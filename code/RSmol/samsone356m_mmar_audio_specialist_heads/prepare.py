"""Native prompt, GT audit and deterministic recording-group split; no audio hashes."""
from collections import Counter, defaultdict
import json
import random
from samsone_stage1 import common, dataset
from samsone356m_attention_knockout import gold
from . import config, arguments, storage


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
    """Greedy squared-error balancing of per-category and total row targets, whole paths."""
    groups = defaultdict(list)
    for r in records:
        groups[r['audio']['path']].append(r)
    if len(groups) < 2:
        raise ValueError('need at least two recording paths for disjoint calibration/evaluation')
    names = list(config.GROUPS)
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
        paths[r['audio']['path']].add(r['split'])
    if any(len(s) != 1 for s in paths.values()) or {r['split'] for r in rows} != {'calibration', 'evaluation'}:
        raise ValueError('split overlap/degeneracy')
    for name in ('calibration', 'evaluation'):
        if manifest['split'][name]['ids'] != [r['id'] for r in rows if r['split'] == name]:
            raise ValueError('split manifest IDs differ')
    return manifest


def ensure(a):
    common.offline(); common.vendor()
    from transformers import AutoTokenizer
    from samsone.inference.models import Samsone356M
    from samsone356m_eval.model import validate_assets
    assets = validate_assets(a)
    tokenizer = AutoTokenizer.from_pretrained(a.text_model_dir, local_files_only=True)
    mapping = {int(v): int(k) for k, v in storage.read(common.PACKAGE/'prune_map.json').items()}
    _, mmar = dataset.helpers()
    rows = mmar.load_mmar_records(a.metadata_json)
    if (len(rows) != 1000 or len({str(r.get('id', '')) for r in rows}) != 1000
            or any(not str(r.get('id', '')).strip() for r in rows)
            or dict(Counter(r.get('category') for r in rows)) != config.GROUPS):
        raise ValueError('complete official MMAR1000/four-category inventory required')
    retained, audit = gold.audit_rows(rows)
    official = mmar.audit_mmar_artifacts(a.metadata_json, a.audio_root, a.evaluation_script, rows)
    if official['status'] != 'PASS':
        excluded = {r['source_index'] for r in audit['excluded']}
        incompatible = {i for i, r in enumerate(rows) if (
            not isinstance(r.get('choices'), list) or not 2 <= len(r['choices']) <= 6
            or any(not isinstance(c, str) for c in r['choices'])
            or not isinstance(r.get('answer'), str) or not r['answer'].strip())}
        if (not official.get('failures') or official.get('audio_files_resolved') != 1000
                or any(not e.startswith('invalid records: ') for e in official['failures'])
                or not incompatible or not incompatible <= excluded):
            raise ValueError('MMAR source/artifact audit failed: '+str(official))
    records = []
    for source_index, row, target in retained:
        path = mmar.resolve_mmar_audio_path(a.audio_root, row['audio_path'])
        r = dict(index=len(records), source_index=source_index, id=str(row['id']),
                 group=row['category'], question=row['question'], choices=row['choices'],
                 gold_index=target, original_record=row, audio={'path': config.canonical(path)})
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
                split=partition, gold_audit=audit, official_audit=official,
                tokenizer=assets['tokenizer'], tokenizer_backend_sha256=assets['tokenizer_backend_sha256'],
                sources={str(p): common.file_sha(p) for p in (a.metadata_json, a.evaluation_script)})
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
