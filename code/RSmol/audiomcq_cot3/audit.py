"""CPU-only streaming metadata audit; never opens audio or loads ML libraries."""
from __future__ import annotations

from collections import Counter
import hashlib
import random
import sqlite3
import time

from . import common as c

FILTER_POLICY = 'exclude only answer-choice match count != 1 after all other schema checks; strip only; preserve source bytes'


class AnswerChoiceMismatch(ValueError):
    """User-authorized exclusion, distinct from malformed metadata errors."""

    def __init__(self, match_count):
        super().__init__('answer must uniquely match one original choice (strip only)')
        self.match_count = match_count


def validate(row, source):
    if not isinstance(row, dict):
        raise ValueError('record must be a JSON object')
    for key in ('source_dataset', 'question_type', 'audio_path', 'question', 'answer', 'unstructured_cot'):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError('missing/non-string/empty field: ' + key)
    identifier = row.get('id')
    if (type(identifier) not in (str, int) or (isinstance(identifier, str) and not identifier.strip())):
        raise ValueError('id must be a nonempty string or integer; its original type is retained')
    if row['source_dataset'] != source:
        raise ValueError('source_dataset differs from filename: ' + source)
    choices = row.get('choices')
    if (not isinstance(choices, list) or len(choices) != 4 or
            any(not isinstance(x, str) or not x.strip() for x in choices)):
        raise ValueError('choices must contain four nonempty strings')
    labels = [row[k] for k in ('audio-contribution', 'audio_contribution') if k in row]
    if not labels or any(x not in ('strong', 'weak') for x in labels) or len(set(labels)) != 1:
        raise ValueError('missing/conflicting strong/weak audio-contribution')
    matches = sum(x.strip() == row['answer'].strip() for x in choices)
    if matches != 1:
        raise AnswerChoiceMismatch(matches)
    return labels[0]


def artifacts(folder):
    return {name: dict(bytes=(folder / name).stat().st_size, sha256=c.file_sha(folder / name))
            for name in ('index.jsonl', 'issues.jsonl', 'filtered_rows.jsonl', 'pilot_selection.json', 'audit_report.json')}


def verify(folder, data_dir, check_sources=True):
    manifest = c.read_json(folder / 'manifest.json')
    body = c.unseal(manifest)
    if body.get('format') != c.AUDIT_FORMAT or body.get('status') != 'AUDIT_PASS':
        raise ValueError('a complete successful CPU audit is required')
    if body.get('filter_policy') != FILTER_POLICY:
        raise ValueError('audit filtering policy differs from the current contract')
    if body['source_identity'] != c.source_identity():
        raise ValueError('audit code identity changed; create a new audit output directory')
    if artifacts(folder) != body['artifacts']:
        raise ValueError('audit artifact content changed')
    if check_sources:
        for item in body['sources']:
            path = data_dir / item['filename']
            if not path.is_file() or path.stat().st_size != item['bytes'] or c.file_sha(path) != item['sha256']:
                raise ValueError('source metadata changed: ' + str(path))
    selection = c.read_json(folder / 'pilot_selection.json')
    if len(selection) != 20 or len({r['sample_key'] for r in selection}) != 20:
        raise ValueError('pilot selection must contain exactly twenty distinct rows')
    wanted = {r['sample_key']: r for r in selection}
    found = set()
    with (folder / 'index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            item = c.parse_json(line)
            if item['sample_key'] in wanted:
                if item.get('status') != 'VALID' or item != wanted[item['sample_key']] or item['sample_key'] in found:
                    raise ValueError('pilot/index disagreement')
                found.add(item['sample_key'])
    if found != set(wanted):
        raise ValueError('pilot selected row missing from index')
    return manifest, selection


def read_record(data_dir, entry):
    # Byte offsets, byte lengths and raw-line hashes refer to the original file.
    if entry.get('status') != 'VALID':
        raise ValueError('only eligible VALID rows may enter inference')
    if entry['filename'] != 'AudioMCQ_' + entry['source_dataset'] + '.jsonl' or entry['source_dataset'] not in c.SOURCES:
        raise ValueError('unregistered source filename')
    with (data_dir / entry['filename']).open('rb') as stream:
        stream.seek(entry['offset'])
        raw = stream.read(entry['length'])
    if hashlib.sha256(raw).hexdigest() != entry['line_sha256']:
        raise ValueError('selected raw line changed: ' + entry['sample_key'])
    row = c.parse_json(raw.decode('utf-8'))
    validate(row, entry['source_dataset'])
    if row['id'] != entry['id']:
        raise ValueError('selected ID changed')
    return row


def prepare(data_dir, output_dir, seed=1234, progress_every=10000):
    start = time.monotonic()
    paths = [data_dir / ('AudioMCQ_' + source + '.jsonl') for source in c.SOURCES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('missing seven-source metadata files: ' + repr(missing))
    with c.lock(output_dir.with_name(output_dir.name + '.lock')):
        if output_dir.exists():
            manifest, _ = verify(output_dir, data_dir)
            if manifest['seed'] != seed:
                raise ValueError('audit sampling seed changed; use a new directory')
            return manifest
        output_dir.mkdir(parents=True)
        issues = Counter(errors=0, exact_duplicate_rows=0, filtered_answer_choice_mismatch=0)
        counts = Counter()
        question_types, contribution, char_hist = Counter(), Counter(), Counter()
        sources, selected = [], []
        global_index, row_errors = 0, 0
        database = output_dir / 'working.sqlite'
        conn = sqlite3.connect(database)
        conn.execute('CREATE TABLE seen (source TEXT, id TEXT, content TEXT, PRIMARY KEY(source,id,content))')
        try:
            with (output_dir / 'index.jsonl').open('w', encoding='utf-8', newline='\n') as index, \
                    (output_dir / 'issues.jsonl').open('w', encoding='utf-8', newline='\n') as diagnostics, \
                    (output_dir / 'filtered_rows.jsonl').open('w', encoding='utf-8', newline='\n') as filtered:
                for source_index, (source, path) in enumerate(zip(c.SOURCES, paths)):
                    before = path.stat()
                    h = hashlib.sha256()
                    n, valid, excluded, invalid = 0, 0, 0, 0
                    reservoir = []
                    quota = 3 if source_index < 6 else 2
                    rng = random.Random(seed + source_index)
                    with path.open('rb') as stream:
                        while True:
                            offset = stream.tell()
                            raw = stream.readline()
                            if not raw:
                                break
                            h.update(raw)
                            n += 1
                            entry = dict(sample_key=f'{source}:{n}', global_index=global_index, filename=path.name,
                                         source_dataset=source, line_number=n, offset=offset, length=len(raw),
                                         line_sha256=hashlib.sha256(raw).hexdigest(), status='INVALID')
                            global_index += 1
                            try:
                                row = c.parse_json(raw.decode('utf-8'))
                                label = validate(row, source)
                            except AnswerChoiceMismatch as exc:
                                issues['filtered_answer_choice_mismatch'] += 1
                                excluded += 1
                                entry.update(id=row['id'], status='FILTERED',
                                             filter_reason='answer_choice_not_unique', answer_match_count=exc.match_count)
                                detail = dict(entry, severity='filtered', error=str(exc),
                                              question=row['question'], answer=row['answer'], choices=row['choices'])
                                diagnostics.write(json_line(detail))
                                filtered.write(json_line(detail))
                            except (ValueError, UnicodeError) as exc:
                                issues['errors'] += 1
                                row_errors += 1
                                invalid += 1
                                diagnostics.write(json_line(dict(entry, severity='error', error=str(exc))))
                            else:
                                entry.update(id=row['id'], question_type=row['question_type'],
                                             audio_contribution=label, cot_characters=len(row['unstructured_cot']), status='VALID')
                                valid += 1
                                question_types[row['question_type']] += 1
                                contribution[label] += 1
                                char_hist[str((len(row['unstructured_cot']) // 100) * 100)] += 1
                                content = c.digest([row['question'], row['choices'], row['answer'], row['unstructured_cot']])
                                cursor = conn.execute('INSERT OR IGNORE INTO seen VALUES (?,?,?)',
                                                      (source, json_line(row['id']).strip(), content))
                                if not cursor.rowcount:
                                    issues['exact_duplicate_rows'] += 1
                                    diagnostics.write(json_line(dict(entry, severity='warning', error='exact repeated QA/CoT; retained')))
                                if len(reservoir) < quota:
                                    reservoir.append(entry)
                                else:
                                    replacement = rng.randrange(valid)
                                    if replacement < quota:
                                        reservoir[replacement] = entry
                            index.write(json_line(entry))
                            if progress_every and global_index % progress_every == 0:
                                print(f'AUDIT_PROGRESS rows={global_index} errors={issues["errors"]} '
                                      f'filtered={issues["filtered_answer_choice_mismatch"]}', flush=True)
                    conn.commit()
                    after = path.stat()
                    if (before.st_size, before.st_mtime_ns, before.st_dev, before.st_ino) != (
                            after.st_size, after.st_mtime_ns, after.st_dev, after.st_ino):
                        raise ValueError('metadata changed while scanning: ' + str(path))
                    if not n:
                        issues['errors'] += 1
                        diagnostics.write(json_line(dict(filename=path.name, severity='error', error='empty source file')))
                    counts[source] = n
                    sources.append(dict(filename=path.name, bytes=before.st_size, mtime_ns=before.st_mtime_ns,
                                        sha256=h.hexdigest(), rows=n, valid_rows=valid,
                                        filtered_rows=excluded, invalid_rows=invalid))
                    selected.extend(reservoir)
                for stream in (index, diagnostics, filtered):
                    stream.flush()
                    __import__('os').fsync(stream.fileno())
            selected.sort(key=lambda e: e['global_index'])
            if len(selected) != 20:
                issues['errors'] += 1
            c.write_json(output_dir / 'pilot_selection.json', selected)
            report = dict(status='AUDIT_FAILED' if issues['errors'] else 'AUDIT_PASS', rows=global_index,
                          eligible_rows=sum(s['valid_rows'] for s in sources),
                          filtered_rows=issues['filtered_answer_choice_mismatch'], invalid_rows=row_errors,
                          filter_policy=FILTER_POLICY,
                          source_counts=dict(counts), question_types=dict(question_types), audio_contribution=dict(contribution),
                          cot_character_histogram=dict(char_hist), issues=dict(issues), seed=seed,
                          pilot_selection_policy='seeded per-source reservoir: 3 each first six sources, 2 TACOS; original order',
                          pilot_selected=len(selected), audio_content_read=False, audio_stat_checked=False,
                          model_weights_loaded=False, structured_cot_used=False, ml_imports_required=False,
                          seconds=time.monotonic() - start)
            c.write_json(output_dir / 'audit_report.json', report)
            conn.close()
            database.unlink()
            if report['status'] != 'AUDIT_PASS':
                return report
            for item in sources:
                if c.stamp(data_dir / item['filename']) != {k: item[k] for k in ('bytes', 'mtime_ns')}:
                    raise ValueError('metadata changed before audit publication: ' + item['filename'])
            manifest = c.seal(dict(format=c.AUDIT_FORMAT, status='AUDIT_PASS', seed=seed, rows=global_index,
                                   eligible_rows=report['eligible_rows'], filtered_rows=report['filtered_rows'],
                                   invalid_rows=row_errors, filter_policy=FILTER_POLICY,
                                   data_dir=str(data_dir), sources=sources, artifacts=artifacts(output_dir),
                                   source_identity=c.source_identity()))
            c.write_json(output_dir / 'manifest.json', manifest)
            return manifest
        except BaseException as exc:
            c.write_json(output_dir / 'failure.json', dict(error=repr(exc), rows_scanned=global_index))
            raise
        finally:
            conn.close()


def json_line(value):
    import json
    return json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n'
