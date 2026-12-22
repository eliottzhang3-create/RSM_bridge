"""Read-only v3 admission from sealed artifacts; no parent rebuild or audio scan."""
from collections import Counter
import csv
from itertools import zip_longest
from pathlib import Path

from mizar_s3_data_prepare.io_utils import digest, iter_rows, loads, sha256_file
from samsone_s2_data_prepare.schema import validate_s2
from samsone_s2_data_prepare.prepare import mapping_entry
from samsone_s2_adqa_upgrade.schema import (
    ADQA_ROWS, COUNT, FILES, FORMAT, POLICY, adapt_adqa, canonical_location, validate_adqa)
from samsone_s2_adqa_upgrade.prepare import rank_sample, TSV_FIELDS


def records(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            value = loads(line)
            if not isinstance(value, dict):
                raise ValueError(f'non-object v3 artifact: {path}:{number}')
            yield value


def resolve_audio(row, path_map):
    entry = path_map.get(row['sample_key'])
    if not isinstance(entry, dict) or not isinstance(entry.get('resolved_path'), str):
        raise ValueError('missing v3 sample-key original recording map')
    path = entry['resolved_path']
    if not Path(path).is_absolute():
        raise ValueError('nonabsolute v3 recording path')
    if row['source'] == 'adqa':
        raw = row['original_metadata']
        expected = dict(audio_mode='single_adqa_original_recording', resolved_path=path,
                        audio_audit_key=path, dataset_relative_path=raw['audio_path'])
        if canonical_location(path) != canonical_location(row['filepath1']):
            raise ValueError('ADQA map differs from original dataset-relative recording')
    else:
        expected = mapping_entry(row, path)
    if entry != expected:
        raise ValueError('v3 recording mapping contract differs')
    return Path(path)


def verify_dataset(root):
    root = Path(root)
    manifest = loads((root/'manifest.json').read_text(encoding='utf-8'))
    body = {k:v for k,v in manifest.items() if k != 'seal_sha256'}
    if (manifest.get('status') != 'PASS' or manifest.get('format') != FORMAT
            or manifest.get('policy') != POLICY or manifest.get('seal_sha256') != digest(body)
            or set(manifest.get('files', {})) != set(FILES)):
        raise ValueError('requires sealed S2 ADQA1000 v3; old v2 is not accepted')
    if {p.name for p in root.iterdir()} != set(FILES) | {'manifest.json'}:
        raise ValueError('unknown v3 dataset artifacts')
    for name, stamp in manifest['files'].items():
        path = root/name
        if (path.is_symlink() or set(stamp) != {'bytes','sha256'}
                or path.stat().st_size != stamp['bytes'] or sha256_file(path) != stamp['sha256']):
            raise ValueError(f'v3 metadata artifact changed: {name}')
    binding = manifest.get('binding', {})
    if (set(binding) != {'parent_manifest','parent_seal_sha256','adqa_metadata','avqa_metadata',
                        'source_dir','adqa_root','seed','code'}
            or type(binding['seed']) is not int or binding['seed'] < 0 or not binding['code']):
        raise ValueError('incomplete v3 parent/producer/sampling identity')
    for name in ('parent_manifest','adqa_metadata'):
        if set(binding[name]) != {'path','bytes','sha256'}:
            raise ValueError('incomplete original metadata provenance')
    # The producer's source and original dataset identities are provenance.
    # Do not reopen parent v2, ADQA eval.jsonl, AVQA annotation or any audio here.
    selected, remaining = list(records(root/'adqa_selected.jsonl')), list(records(root/'adqa_reference_remaining.jsonl'))
    if len(selected) != COUNT or len(remaining) != ADQA_ROWS-COUNT:
        raise ValueError('ADQA selected/nonselected partition has wrong size')
    all_adqa, original_ids = {}, set()
    for split in (selected, remaining):
        previous = -1
        for item in split:
            index, raw = item.get('source_row_index'), item.get('metadata')
            validate_adqa(raw)
            if (type(index) is not int or not previous < index < ADQA_ROWS or index in all_adqa
                    or raw['id'] in original_ids or item.get('source_record_sha256') != digest(raw)
                    or set(item) != {'source_row_index','source_record_sha256','metadata'}):
                raise ValueError('invalid ADQA original partition/record identity')
            all_adqa[index] = raw
            original_ids.add(raw['id']); previous = index
    if set(all_adqa) != set(range(ADQA_ROWS)):
        raise ValueError('ADQA partition does not cover original source indices')
    chosen = sorted(rank_sample(list(all_adqa.items()), binding['seed'], 'adqa_add', lambda x:x[1]['id'], COUNT))
    if [i for i,_ in chosen] != [r['source_row_index'] for r in selected]:
        raise ValueError('sealed ADQA selection does not match fixed seed')
    pool = list(records(root/'avqa_candidate_pool.jsonl'))
    pool_keys, pool_indices, previous = set(), set(), -1
    for item in pool:
        if (set(item) != {'row_index','sample_key','annotation_id','relation','label_source'}
                or type(item['row_index']) is not int or not previous < item['row_index'] < manifest['rows']
                or item['sample_key'] in pool_keys or item['relation'] not in ('both','sound',None)
                or type(item['annotation_id']) is not int):
            raise ValueError('invalid AVQA replacement candidate inventory')
        pool_keys.add(item['sample_key']); pool_indices.add(item['row_index']); previous=item['row_index']
    removed = sorted(rank_sample(pool, binding['seed'], 'avqa_remove', lambda x:x['sample_key'], COUNT),key=lambda x:x['row_index'])
    pairs = list(records(root/'replacement_pairs.jsonl'))
    if len(pairs) != COUNT:
        raise ValueError('requires exactly 1000 AVQA-to-ADQA replacements')
    pair_map = {}
    for pair, old, (i, raw) in zip(pairs, removed, chosen):
        parent = pair['removed_metadata']
        validate_s2(parent)
        expected = adapt_adqa(raw, i, binding['adqa_root'], digest)
        if (pair != dict(row_index=old['row_index'], avqa=old, removed_metadata=parent,
                         removed_record_sha256=digest(parent), adqa_source_row_index=i, adqa_id=raw['id'],
                         added_sample_key=expected['sample_key'], added_record_sha256=digest(expected))
                or parent['source'] != 'avqa' or parent['sample_key'] != old['sample_key']):
            raise ValueError('invalid original AVQA/new ADQA replacement proof')
        pair_map[pair['row_index']] = (pair, expected)
    paths = loads((root/'audio_path_map.json').read_text(encoding='utf-8'))
    audited = {}
    for item in records(root/'audio_audit.jsonl'):
        key = item.get('resolved_path')
        if (not isinstance(key, str) or not Path(key).is_absolute() or key in audited
                or set(item) != {'resolved_path','stat','check_type','decode_status','audio_content_read'}
                or item['check_type'] != 'regular_nonempty_file_stat_only' or item['decode_status'] != 'NOT_CHECKED'
                or item['audio_content_read'] is not False or set(item['stat']) != {'bytes','mtime_ns','device','inode'}
                or any(type(v) is not int for v in item['stat'].values()) or item['stat']['bytes'] <= 0):
            raise ValueError('invalid unique v3 stat-only audio inventory')
        audited[key] = item['stat']
    counts, keys, ids, used, avqa_present = Counter(), set(), set(), set(), set()
    import hashlib
    strong = hashlib.sha256()
    total = 0
    with (root/'resolved_paths.tsv').open(encoding='utf-8',newline='') as handle:
        tsv = csv.DictReader(handle,delimiter='\t')
        if tsv.fieldnames != list(TSV_FIELDS):
            raise ValueError('wrong v3 TSV schema')
        for index, (row, proof, resolved) in enumerate(zip_longest(iter_rows(root/'train.json'),records(root/'selection.jsonl'),tsv)):
            if row is None or proof is None or resolved is None:
                raise ValueError('v3 train/selection/TSV coverage mismatch')
            if index in pair_map:
                pair, expected = pair_map[index]
                if row != expected:
                    raise ValueError('ADQA supervision/original slots were changed')
                origin, original_index = 'ADQA_eval', pair['adqa_source_row_index']
                original_sha = row['source_record_sha256']
            else:
                validate_s2(row)
                origin, original_index, original_sha = 'parent_s2', index, digest(row)
                if row['source'] == 'audiomcq':
                    strong.update((canonical_pair(index,row)+'\n').encode('utf-8'))
                else:
                    avqa_present.add((index,row['sample_key']))
            key = row['sample_key']; path = str(resolve_audio(row,paths))
            if key in keys or row['id'] in ids or path not in audited:
                raise ValueError('duplicate v3 sample ID or missing recording stat')
            expected_proof = dict(row_index=index,sample_key=key,origin=origin,origin_row_index=original_index,
                                  source_record_sha256=original_sha,record_sha256=digest(row),resolved_path=path)
            expected_tsv = dict(row_index=index,sample_key=key,source_dataset=row['source_dataset'],
                                origin=origin,origin_row_index=original_index,resolved_path=path)
            if proof != expected_proof or resolved != {k:str(v) for k,v in expected_tsv.items()}:
                raise ValueError('v3 row position/source lineage differs')
            keys.add(key); ids.add(row['id']); used.add(path);counts[row['source_dataset']]+=1; total+=1
    if any((p['row_index'],p['sample_key']) not in avqa_present and p['row_index'] not in pair_map for p in pool):
        raise ValueError('candidate pool does not belong to retained original AVQA')
    report = loads((root/'dataset_report.json').read_text(encoding='utf-8'))
    parent_counts = Counter(report.get('parent_counts', {}))
    expected_counts=parent_counts.copy();expected_counts['AVQA']-=COUNT;expected_counts['ADQA']+=COUNT
    labels=report.get('labels',{});relation_counts=labels.get('relation_counts',{})
    if (labels.get('mode') == 'both_only' and any(p['relation'] != 'both' for p in pool)
            or labels.get('mode') == 'all_avqa_no_labels' and any(p['relation'] is not None for p in pool)
            or labels.get('mode') not in ('both_only','all_avqa_no_labels')
            or labels.get('candidate_rows') != len(pool) or labels.get('retained_avqa') != parent_counts['AVQA']
            or sum(relation_counts.values()) != parent_counts['AVQA']):
        raise ValueError('AVQA label-mode/pool report contradicts sealed replacements')
    if (total != manifest['rows'] or total != sum(parent_counts.values()) or counts != +expected_counts
            or report.get('status') != 'PASS' or report.get('format') != FORMAT or report.get('policy') != POLICY
            or report.get('binding') != binding or report.get('rows') != total or report.get('source_counts') != dict(counts)
            or report.get('added_adqa') != COUNT or report.get('removed_avqa') != COUNT
            or report.get('adqa_nonselected') != ADQA_ROWS-COUNT or not report.get('strongac_unchanged')
            or report.get('strongac_row_position_record_sha256') != strong.hexdigest()
            or report.get('untouched_parent_rows') != total-COUNT
            or report.get('decode_status') != 'NOT_CHECKED' or report.get('audio_content_read') is not False
            or report.get('waveform_processing') != 'NOT_RUN' or report.get('unique_audio_files') != len(audited)
            or report.get('unique_audio_bytes') != sum(v['bytes'] for v in audited.values())
            or set(paths) != keys or set(audited) != used):
        raise ValueError('v3 composition/StrongAC/complete audio coverage report differs')
    return manifest


def canonical_pair(index,row):
    from mizar_s3_data_prepare.io_utils import canonical
    return canonical([index,row])
