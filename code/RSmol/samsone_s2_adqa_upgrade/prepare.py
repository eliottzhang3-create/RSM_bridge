"""Read-only parent validation, deterministic replacement and no-replace publication."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback

from mizar_s3_data_prepare.io_utils import (canonical, digest, identity, iter_rows, loads,
                                           publish, sha256_file, sync, write_json)
from samsone_s2_data_prepare.audio import AudioAuditor
from samsone_s2_data_prepare.prepare import resolve_audio, verify_dataset as verify_parent
from .schema import (ADQA_ROWS, BASE, COUNT, FILES, FORMAT, POLICY, adapt_adqa,
                     annotation_id, canonical_location, normalized, validate_adqa)

PACKAGE = Path(__file__).resolve().parent
TSV_FIELDS = ('row_index', 'sample_key', 'source_dataset', 'origin', 'origin_row_index', 'resolved_path')
DEPENDENCIES = [f'{folder}/{name}' for folder, names in (
    ('samsone_s2_data_prepare', ('__init__.py', 'prepare.py', 'schema.py', 'mapping.py', 'audio.py')),
    ('mizar_s3_data_prepare', ('__init__.py', 'prepare.py', 'mapping.py', 'audio.py', 'io_utils.py')))
    for name in names]


def source_identity():
    base = PACKAGE.parent
    files = [*PACKAGE.glob('*.py'), base/'prepare_samsone_s2_adqa_upgrade.py',
             base/'prepare_samsone_s2_adqa_upgrade.sh', *(base/x for x in DEPENDENCIES)]
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for p in sorted(files)}


def file_identity(path):
    result = identity(path)
    result['path'] = canonical_location(result['path'])
    return result


def event(name, **values):
    print(canonical(dict(event=name, **values)), flush=True)


def jsonl(path, rows):
    with Path(path).open('w', encoding='utf-8', newline='\n') as out:
        for row in rows:
            out.write(canonical(row) + '\n')
        sync(out)


def read_jsonl(path):
    # Strict physical lines; unlike generic parent JSON readers, blank lines are errors.
    with Path(path).open(encoding='utf-8-sig') as stream:
        for i, line in enumerate(stream):
            row = loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'non-object JSONL row {i}: {path}')
            yield row


def rank_sample(rows, seed, stream, key, count=COUNT):
    ids = [str(key(x)) for x in rows]
    if len(ids) != len(set(ids)) or len(ids) < count:
        raise ValueError(f'{stream} pool must contain at least {count} unique IDs; found {len(ids)}')
    return sorted(rows, key=lambda x: (digest([seed, stream, str(key(x))]), str(key(x))))[:count]


def _relation(value, context):
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str) or normalized(value) not in {'sound', 'both'}:
        raise ValueError(f'unknown/non-audio AVQA relation at {context}: {value!r}')
    return normalized(value)


def _evidence_relations(evidence):
    values = []
    if isinstance(evidence, dict):
        if 'question_relation' in evidence:
            values.append(evidence['question_relation'])
        # Only exact evidence for this sample, never infer labels from recording anchors.
        for name in ('evidence', 'sealed_s3'):
            if name in evidence:
                values.extend(_evidence_relations(evidence[name]))
    return values


def relation_pool(source, annotation):
    """Read all retained AVQA; consult annotations without audio directory scans."""
    retained, needed = [], set()
    pairs = zip_longest(iter_rows(source/'train.json'), iter_rows(source/'selection.jsonl'))
    for i, (row, selection) in enumerate(pairs):
        if row is None or selection is None:
            raise ValueError('parent train/selection length mismatch')
        if row['source'] != 'avqa':
            continue
        raw_values = _evidence_relations(selection['evidence'])
        if 'question_relation' in row:
            raw_values.append(row['question_relation'])
        values = {_relation(x, row['sample_key']) for x in raw_values} - {None}
        if len(values) > 1:
            raise ValueError(f'contradictory saved AVQA relations: {row["sample_key"]}')
        raw_id = annotation_id(row)
        needed.add(raw_id)
        retained.append(dict(row_index=i, sample_key=row['sample_key'], annotation_id=raw_id,
                             relation=next(iter(values), None), label_source='saved_evidence' if values else 'missing',
                             choices=row['choices'], gold=row['gold_option_index']))
    # The default annotation is optional if absent; an existing malformed file must fail.
    annotation_identity, found, annotation_has_labels = None, {}, False
    if annotation is not None and Path(annotation).exists():
        annotation_identity = file_identity(annotation)
        for raw in iter_rows(annotation):
            rid = raw.get('id')
            if type(rid) is not int or rid < 0:
                raise ValueError('AVQA annotation requires nonnegative integer IDs')
            if raw.get('question_relation') is not None and str(raw['question_relation']).strip():
                annotation_has_labels = True
            if rid not in needed:
                continue
            if rid in found:
                raise ValueError(f'duplicate original AVQA annotation ID: {rid}')
            found[rid] = raw
        for item in retained:
            raw = found.get(item['annotation_id'])
            if raw is None:
                continue
            choices, gold = raw.get('multi_choice'), raw.get('answer')
            if (not isinstance(choices, list) or len(choices) != 4
                    or any(not isinstance(x, str) for x in choices)
                    or [normalized(x) for x in choices] != [normalized(x) for x in item['choices']]
                    or type(gold) is not int or gold != item['gold']):
                raise ValueError(f'AVQA annotation options/gold mismatch: {item["sample_key"]}')
            label = _relation(raw.get('question_relation'), item['sample_key'])
            if label is not None:
                if item['relation'] is not None and item['relation'] != label:
                    raise ValueError(f'saved/original AVQA label conflict: {item["sample_key"]}')
                item.update(relation=label, label_source='saved_and_original' if item['relation'] else 'original_annotation')
    counts = Counter(x['relation'] or 'unknown' for x in retained)
    labelled = bool(counts['sound'] + counts['both']) or annotation_has_labels
    candidates = [x for x in retained if x['relation'] == 'both'] if labelled else retained
    if len(candidates) < COUNT:
        raise ValueError(f'AVQA replacement pool insufficient: {len(candidates)} < {COUNT}; labels={dict(counts)}; Sound never used as top-up')
    pool = [{k: v for k, v in item.items() if k not in ('choices', 'gold')} for item in candidates]
    return pool, dict(mode='both_only' if labelled else 'all_avqa_no_labels',
                      retained_avqa=len(retained), relation_counts=dict(counts), candidate_rows=len(pool),
                      original_annotation_label_system_present=annotation_has_labels), annotation_identity


def load_adqa(path):
    before = file_identity(path)
    rows, seen = [], set()
    for i, row in enumerate(read_jsonl(path)):
        try:
            validate_adqa(row)
            if row['id'] in seen:
                raise ValueError('duplicate ADQA ID')
            seen.add(row['id'])
        except Exception as exc:
            raise ValueError(f'ADQA line {i+1}, id={row.get("id")}: {exc}') from exc
        rows.append(row)
    if len(rows) != ADQA_ROWS or file_identity(path) != before:
        raise ValueError(f'ADQA requires stable complete {ADQA_ROWS} rows; found {len(rows)}')
    return rows, before


def check_paths(source, adqa_root, annotation, output):
    source, adqa_root = Path(source).resolve(strict=True), Path(adqa_root).resolve(strict=True)
    raw_output = Path(output).absolute()
    if raw_output.is_symlink():
        raise ValueError('output must not be a symlink')
    output = raw_output.resolve()
    protected = [source, adqa_root]
    if annotation is not None:
        protected.append(Path(annotation).absolute().resolve())
    for protected_root in protected:
        if output == protected_root or output.is_relative_to(protected_root) or protected_root.is_relative_to(output):
            raise ValueError(f'output overlaps read-only source: {output} / {protected_root}')
    output_identity = Path(canonical_location(output))
    # Read sealed path metadata before creating anything; never stat/open these audio files.
    for item in iter_rows(source/'audio_audit.jsonl'):
        audio_parent = Path(canonical_location(Path(item['resolved_path']).parent))
        if output_identity == audio_parent or output_identity.is_relative_to(audio_parent) or audio_parent.is_relative_to(output_identity):
            raise ValueError(f'output overlaps read-only source audio directory: {audio_parent}')
    return source, adqa_root, output


def context(source, adqa_root, annotation, seed):
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    event('VERIFY_PARENT_METADATA', source=str(source), audio_stat_run=False)
    parent_identity = file_identity(source/'manifest.json')
    parent = verify_parent(source, check_audio=False)
    adqa, adqa_identity = load_adqa(adqa_root/'eval.jsonl')
    pool, labels, annotation_identity = relation_pool(source, annotation)
    removed = sorted(rank_sample(pool, seed, 'avqa_remove', lambda x: x['sample_key']), key=lambda x: x['row_index'])
    selected = sorted(rank_sample(list(enumerate(adqa)), seed, 'adqa_add', lambda x: x[1]['id']), key=lambda x: x[0])
    replacements = {old['row_index']: (old, i, row) for old, (i, row) in zip(removed, selected)}
    binding = dict(parent_manifest=parent_identity, parent_seal_sha256=parent['seal_sha256'],
                   adqa_metadata=adqa_identity, avqa_metadata=annotation_identity,
                   source_dir=canonical_location(source), adqa_root=canonical_location(adqa_root),
                   seed=seed, code=source_identity())
    event('REPLACEMENT_PLAN', **labels, selected_adqa=len(selected), removed_avqa=len(removed), seed=seed)
    return dict(parent=parent, adqa=adqa, pool=pool, labels=labels, selected=selected,
                replacements=replacements, binding=binding)


def adqa_mapping(row, root):
    path = (root/row['audio_path']).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f'ADQA audio escapes dataset root: {row["id"]}')
    _, stamp = AudioAuditor.stat(path)
    location = canonical_location(path)
    entry = dict(audio_mode='single_adqa_original_recording', resolved_path=location,
                 audio_audit_key=location, dataset_relative_path=row['audio_path'])
    audit = dict(resolved_path=location, stat=stamp, check_type='regular_nonempty_file_stat_only',
                 decode_status='NOT_CHECKED', audio_content_read=False)
    return entry, audit


def products(source, adqa_root, stage, ctx, output):
    old_paths = loads((source/'audio_path_map.json').read_text(encoding='utf-8'))
    old_audit = {r['resolved_path']: r for r in iter_rows(source/'audio_audit.jsonl')}
    paths, audits, counts, pairs = {}, {}, Counter(), []
    strong_before, strong_after = hashlib.sha256(), hashlib.sha256()
    selected_rows = {i for i, _ in ctx['selected']}
    jsonl(stage/'avqa_candidate_pool.jsonl', ctx['pool'])
    jsonl(stage/'adqa_selected.jsonl', (dict(source_row_index=i, source_record_sha256=digest(r), metadata=r) for i,r in ctx['selected']))
    jsonl(stage/'adqa_reference_remaining.jsonl', (dict(source_row_index=i, source_record_sha256=digest(r), metadata=r)
          for i,r in enumerate(ctx['adqa']) if i not in selected_rows))
    with (stage/'train.json').open('w', encoding='utf-8', newline='\n') as train, \
            (stage/'selection.jsonl').open('w', encoding='utf-8', newline='\n') as selection, \
            (stage/'resolved_paths.tsv').open('w', encoding='utf-8', newline='') as tsv:
        writer = csv.DictWriter(tsv, fieldnames=TSV_FIELDS, delimiter='\t')
        writer.writeheader()
        train.write('[')
        ids, keys, count = set(), set(), 0
        for index, row in enumerate(iter_rows(source/'train.json')):
            old = row
            if index in ctx['replacements']:
                removed, adqa_index, raw = ctx['replacements'][index]
                row = adapt_adqa(raw, adqa_index, adqa_root, digest)
                mapping, audio_audit = adqa_mapping(raw, adqa_root)
                origin, origin_index = 'ADQA_eval', adqa_index
                pairs.append(dict(row_index=index, avqa=removed, removed_metadata=old,
                                  removed_record_sha256=digest(old), adqa_source_row_index=adqa_index,
                                  adqa_id=raw['id'], added_sample_key=row['sample_key'], added_record_sha256=digest(row)))
            else:
                mapping = old_paths[row['sample_key']]
                path = str(resolve_audio(row, old_paths))
                audio_audit = old_audit[path]
                origin, origin_index = 'parent_s2', index
            path = mapping['resolved_path']
            # Parent paths are already sealed resolved paths. Do not resolve/stat old audio again.
            protected_audio_parent = Path(canonical_location(Path(path).parent))
            output_identity = Path(canonical_location(output))
            if output_identity == protected_audio_parent or output_identity.is_relative_to(protected_audio_parent) or protected_audio_parent.is_relative_to(output_identity):
                raise ValueError('output overlaps source audio directory')
            if row['id'] in ids or row['sample_key'] in keys:
                raise ValueError('duplicate/colliding final question ID or sample_key')
            ids.add(row['id']); keys.add(row['sample_key'])
            if path in audits and audits[path] != audio_audit:
                raise ValueError(f'conflicting audio stamps: {path}')
            paths[row['sample_key']], audits[path] = mapping, audio_audit
            if index:
                train.write(',\n')
            train.write(canonical(row))
            proof = dict(row_index=index, sample_key=row['sample_key'], origin=origin,
                         origin_row_index=origin_index, source_record_sha256=digest(raw if origin == 'ADQA_eval' else old),
                         record_sha256=digest(row), resolved_path=path)
            selection.write(canonical(proof)+'\n')
            writer.writerow(dict(row_index=index, sample_key=row['sample_key'], source_dataset=row['source_dataset'],
                                 origin=origin, origin_row_index=origin_index, resolved_path=path))
            if old['source'] == 'audiomcq':
                strong_before.update((canonical([index, old])+'\n').encode('utf-8'))
                strong_after.update((canonical([index, row])+'\n').encode('utf-8'))
            counts[row['source_dataset']] += 1
            count += 1
            if count % 50000 == 0:
                event('WRITE_MANIFEST', rows=count, expected=ctx['parent']['rows'])
        train.write(']\n')
        for handle in (train, selection, tsv):
            sync(handle)
    if count != ctx['parent']['rows'] or len(pairs) != COUNT or strong_before.digest() != strong_after.digest():
        raise ValueError('row count/replacement coverage/StrongAC preservation failed')
    jsonl(stage/'replacement_pairs.jsonl', pairs)
    write_json(stage/'audio_path_map.json', paths)
    jsonl(stage/'audio_audit.jsonl', (audits[p] for p in sorted(audits)))
    report = dict(status='PASS', format=FORMAT, policy=POLICY, binding=ctx['binding'],
                  rows=count, parent_counts=loads((source/'dataset_report.json').read_text(encoding='utf-8'))['kept_by_source'],
                  source_counts=dict(counts), added_adqa=COUNT, removed_avqa=COUNT,
                  adqa_nonselected=ADQA_ROWS-COUNT, labels=ctx['labels'],
                  strongac_row_position_record_sha256=strong_after.hexdigest(), strongac_unchanged=True,
                  untouched_parent_rows=count-COUNT, unique_audio_files=len(audits),
                  unique_audio_bytes=sum(x['stat']['bytes'] for x in audits.values()),
                  inherited_audio_stat_rechecked=False, selected_adqa_audio_stat_checked=True,
                  decode_status='NOT_CHECKED', audio_content_read=False, waveform_processing='NOT_RUN',
                  training_loader_integrated=False, adqa_full_evaluation_reference_only=True)
    write_json(stage/'dataset_report.json', report)
    return report


def verify_products(root, source, adqa_root, ctx, *, check_audio=True):
    """Independent row reconstruction and inventory verification, beyond file checksums."""
    root = Path(root)
    manifest = loads((root/'manifest.json').read_text(encoding='utf-8'))
    body = {k:v for k,v in manifest.items() if k != 'seal_sha256'}
    if (manifest.get('status') != 'PASS' or manifest.get('format') != FORMAT
            or manifest.get('policy') != POLICY or manifest.get('binding') != ctx['binding']
            or manifest.get('seal_sha256') != digest(body) or set(manifest.get('files', {})) != set(FILES)):
        raise ValueError('wrong output format/binding/policy/seal/inventory')
    if set(x.name for x in root.iterdir()) != set(FILES) | {'manifest.json'}:
        raise ValueError('unexpected output files or directories')
    for name, stamp in manifest['files'].items():
        if (root/name).is_symlink() or file_identity(root/name) != dict(path=canonical_location((root/name).resolve()), **stamp):
            raise ValueError(f'output artifact changed: {name}')
    old_paths = loads((source/'audio_path_map.json').read_text(encoding='utf-8'))
    old_audits = {x['resolved_path']:x for x in iter_rows(source/'audio_audit.jsonl')}
    paths = loads((root/'audio_path_map.json').read_text(encoding='utf-8'))
    audits_list = list(read_jsonl(root/'audio_audit.jsonl'))
    audits = {x['resolved_path']:x for x in audits_list}
    if len(audits) != len(audits_list):
        raise ValueError('duplicate output audio audit')
    counts, used, keys, ids, expected_pairs = Counter(), set(), set(), set(), []
    strong = hashlib.sha256()
    total = 0
    with (root/'resolved_paths.tsv').open(encoding='utf-8', newline='') as handle:
        tsv = csv.DictReader(handle, delimiter='\t')
        if tsv.fieldnames != list(TSV_FIELDS):
            raise ValueError('wrong resolved TSV schema')
        for index, (old, row, proof, resolved) in enumerate(zip_longest(iter_rows(source/'train.json'), iter_rows(root/'train.json'), read_jsonl(root/'selection.jsonl'), tsv)):
            if any(x is None for x in (old, row, proof, resolved)):
                raise ValueError('parent/output/selection/TSV coverage mismatch')
            if index in ctx['replacements']:
                removed, i, raw = ctx['replacements'][index]
                expected = adapt_adqa(raw, i, adqa_root, digest)
                # Use the sealed resolved path; validate its dataset containment independently.
                location = canonical_location((adqa_root/raw['audio_path']).resolve())
                if not (adqa_root/raw['audio_path']).resolve().is_relative_to(adqa_root):
                    raise ValueError('ADQA audio path escapes dataset')
                mapping = dict(audio_mode='single_adqa_original_recording', resolved_path=location,
                               audio_audit_key=location, dataset_relative_path=raw['audio_path'])
                audit = audits.get(location)
                if (not isinstance(audit, dict) or set(audit) != {'resolved_path','stat','check_type','decode_status','audio_content_read'}
                        or audit['check_type'] != 'regular_nonempty_file_stat_only' or audit['decode_status'] != 'NOT_CHECKED'
                        or audit['audio_content_read'] is not False or type(audit['stat'].get('bytes')) is not int
                        or audit['stat']['bytes'] <= 0 or type(audit['stat'].get('mtime_ns')) is not int):
                    raise ValueError('ADQA stat-only audit missing or invalid')
                if check_audio:
                    AudioAuditor.verify_saved_stat(location, audit['stat'])
                origin, origin_index = 'ADQA_eval', i
                source_sha = digest(raw)
                expected_pairs.append(dict(row_index=index, avqa=removed, removed_metadata=old,
                                           removed_record_sha256=digest(old), adqa_source_row_index=i,
                                           adqa_id=raw['id'], added_sample_key=expected['sample_key'], added_record_sha256=digest(expected)))
            else:
                expected, mapping = old, old_paths[old['sample_key']]
                audit = old_audits[mapping['resolved_path']]
                origin, origin_index, source_sha = 'parent_s2', index, digest(old)
            path = mapping['resolved_path']
            expected_proof = dict(row_index=index, sample_key=expected['sample_key'], origin=origin,
                                  origin_row_index=origin_index, source_record_sha256=source_sha,
                                  record_sha256=digest(expected), resolved_path=path)
            expected_tsv = dict(row_index=index, sample_key=expected['sample_key'], source_dataset=expected['source_dataset'],
                                origin=origin, origin_row_index=origin_index, resolved_path=path)
            if (row != expected or proof != expected_proof or paths.get(row['sample_key']) != mapping
                    or audits.get(path) != audit or resolved != {k:str(v) for k,v in expected_tsv.items()}):
                raise ValueError(f'row/order/original object/mapping/lineage mismatch at {index}')
            if row['sample_key'] in keys or row['id'] in ids:
                raise ValueError('duplicate output IDs')
            keys.add(row['sample_key']); ids.add(row['id']); used.add(path)
            counts[row['source_dataset']] += 1
            if old['source'] == 'audiomcq':
                strong.update((canonical([index,row])+'\n').encode('utf-8'))
            total += 1
    chosen = {i for i,_ in ctx['selected']}
    expected_splits = {
        'avqa_candidate_pool.jsonl': ctx['pool'], 'replacement_pairs.jsonl':expected_pairs,
        'adqa_selected.jsonl':[dict(source_row_index=i,source_record_sha256=digest(r),metadata=r) for i,r in ctx['selected']],
        'adqa_reference_remaining.jsonl':[dict(source_row_index=i,source_record_sha256=digest(r),metadata=r) for i,r in enumerate(ctx['adqa']) if i not in chosen]}
    for name, expected_rows in expected_splits.items():
        if list(read_jsonl(root/name)) != expected_rows:
            raise ValueError(f'sampling/partition/provenance mismatch: {name}')
    report = loads((root/'dataset_report.json').read_text(encoding='utf-8'))
    expected_counts = Counter(loads((source/'dataset_report.json').read_text(encoding='utf-8'))['kept_by_source'])
    parent_counts = dict(expected_counts)
    expected_counts['AVQA'] -= COUNT
    expected_counts['ADQA'] += COUNT
    expected_counts = +expected_counts
    if (total != ctx['parent']['rows'] or manifest.get('rows') != total
            or counts != expected_counts or keys != set(paths) or used != set(audits)
            or report != dict(status='PASS', format=FORMAT, policy=POLICY, binding=ctx['binding'],
                rows=total, parent_counts=parent_counts, source_counts=dict(counts), added_adqa=COUNT, removed_avqa=COUNT,
                adqa_nonselected=ADQA_ROWS-COUNT, labels=ctx['labels'],
                strongac_row_position_record_sha256=strong.hexdigest(), strongac_unchanged=True,
                untouched_parent_rows=total-COUNT, unique_audio_files=len(audits),
                unique_audio_bytes=sum(x['stat']['bytes'] for x in audits.values()),
                inherited_audio_stat_rechecked=False, selected_adqa_audio_stat_checked=True,
                decode_status='NOT_CHECKED', audio_content_read=False, waveform_processing='NOT_RUN',
                training_loader_integrated=False, adqa_full_evaluation_reference_only=True)):
        raise ValueError('final counts/report/StrongAC/complete inventory mismatch')
    return manifest


def recheck_inputs(source, adqa_root, annotation, ctx):
    if (file_identity(source/'manifest.json') != ctx['binding']['parent_manifest']
            or verify_parent(source, check_audio=False)['seal_sha256'] != ctx['parent']['seal_sha256']
            or file_identity(adqa_root/'eval.jsonl') != ctx['binding']['adqa_metadata']
            or source_identity() != ctx['binding']['code']):
        raise ValueError('read-only parent/input/code changed during upgrade')
    saved = ctx['binding']['avqa_metadata']
    actual = file_identity(annotation) if annotation is not None and Path(annotation).exists() else None
    if actual != saved:
        raise ValueError('AVQA metadata availability/content changed during upgrade')


def execute(source, adqa_root, annotation, output, *, seed=1234, verify_only=False):
    source, adqa_root, output = check_paths(source, adqa_root, annotation, output)
    if verify_only and not output.is_dir():
        raise ValueError('verify-only requires a complete existing output')
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name+'.lock')
    fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    stage = None
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(canonical(dict(pid=os.getpid(), output=str(output)))+'\n'); sync(stream)
        ctx = context(source, adqa_root, annotation, seed)
        if output.exists():
            result = verify_products(output, source, adqa_root, ctx)
            recheck_inputs(source, adqa_root, annotation, ctx)
            event('S2_ADQA_UPGRADE_VERIFIED' if verify_only else 'S2_ADQA_UPGRADE_REUSED',
                  output=str(output), rows=result['rows'], decode_status='NOT_CHECKED', audio_content_read=False)
            return result
        stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'.building-', dir=output.parent))
        products(source, adqa_root, stage, ctx, output)
        manifest = dict(status='PASS', format=FORMAT, policy=POLICY, binding=ctx['binding'], rows=ctx['parent']['rows'],
                        files={name:{k:v for k,v in file_identity(stage/name).items() if k != 'path'} for name in FILES})
        manifest['seal_sha256'] = digest(manifest)
        write_json(stage/'manifest.json', manifest)
        verify_products(stage, source, adqa_root, ctx)
        recheck_inputs(source, adqa_root, annotation, ctx)
        publish(stage, output)
        stage = None
        event('S2_ADQA_UPGRADE_READY', output=str(output), rows=manifest['rows'], added_adqa=COUNT, removed_avqa=COUNT,
              label_mode=ctx['labels']['mode'], decode_status='NOT_CHECKED', audio_content_read=False)
        return manifest
    except Exception as exc:
        if stage is not None:
            write_json(stage/'failure.json', dict(status='FAILED', output_published=False,
                       error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=Path(BASE+'/data/Mizar/s2_samsone_paths_filtered_v2'))
    parser.add_argument('--adqa-root', type=Path, default=Path(BASE+'/data/ADQA'))
    parser.add_argument('--avqa-metadata', type=Path, default=Path(BASE+'/data/AVQA/train_r1aqa_line.json'))
    parser.add_argument('--output-dir', type=Path, default=Path(BASE+'/data/Mizar/s2_samsone_adqa1000_replace_avqa_v3'))
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--check-args', action='store_true')
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    if args.check_args:
        event('CHECK_ARGS', **{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              format=FORMAT, replacement_count=COUNT, adqa_rows=ADQA_ROWS, cpu_only=True,
              audio_content_read=False, decode_status='NOT_CHECKED', scheduler_submission=False)
        return 0
    try:
        if sys.version_info < (3,10):
            raise RuntimeError('Python 3.10+ required')
        execute(args.source_dir, args.adqa_root, args.avqa_metadata, args.output_dir,
                seed=args.seed, verify_only=args.verify_only)
        return 0
    except Exception as exc:
        event('S2_ADQA_UPGRADE_FAILED', error=str(exc), output_published=False, traceback=traceback.format_exc())
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
