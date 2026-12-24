"""MMAU input adapter: preserve original reader paths OR encoded parquet bytes.

No resampling/decoding/transcoding happens while staging embedded bytes. The
native SoundFile frontend later consumes exactly this encoded byte stream.
This module is MMAU-local so existing CA code and source bindings stay intact.
"""
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
from samsone_stage1 import common

CANONICAL_MMAR_SHA = 'ce5920e8d0677ae3eac2dfb2307fbea5731bbe52e8cc5887ad2467158e334788'


def embedded_relative(digest):
    if not re.fullmatch('[0-9a-f]{64}', str(digest)):
        raise ValueError('embedded audio requires a valid SHA256 identity')
    return Path('encoded')/digest/'audio.bin'


def stage_audio_source(a, sample):
    """Return portable source metadata and the actual path for this invocation.

    File choices remain the existing reader's choices. Embedded payloads are
    copied byte-for-byte to a content-addressed cache under this output root;
    no ID-named WAVs are created in the official dataset, preserving the
    reader's future source preference and the encoded content identity.
    """
    kind = sample.get('audio_source_kind')
    digest = sample.get('audio_source_sha256')
    payload = sample.get('audio', {})
    if kind == 'file':
        if set(payload) != {'path'}:
            raise ValueError('reader file source must supply exactly its native path')
        actual = Path(payload['path']).resolve()
        if actual != Path(sample['audio_path']).resolve() or not actual.is_file() or actual.stat().st_size <= 0:
            raise ValueError('reader file/audio_path identity differs')
        if common.file_sha(actual) != digest:
            raise ValueError('reader file content changed during catalog admission')
        for scope in ('audio_root', 'dataset_dir'):
            base = getattr(a, scope).resolve()
            if actual.is_relative_to(base):
                return dict(audio_source_kind=kind, audio_path_scope=scope,
                            audio_relative=actual.relative_to(base).as_posix(), encoded_sha256=digest), actual
        return dict(audio_source_kind=kind, audio_path_scope='external_absolute',
                    audio_relative=actual.as_posix(), encoded_sha256=digest), actual
    if kind != 'embedded_encoded_bytes' or set(payload) != {'bytes'}:
        raise ValueError('unsupported native MMAU encoded audio source: '+repr(kind))
    content = bytes(payload['bytes'])
    if not content or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError('embedded payload differs from native reader content identity')
    relative = embedded_relative(digest)
    path = (a.output_root/'_input_audio'/relative).resolve()
    root = (a.output_root/'_input_audio').resolve()
    if not path.is_relative_to(root):
        raise ValueError('embedded cache escaped output root')
    from samsone356m_mesh_l1424_mechanisms.frontend import cache_lock
    with cache_lock(path.parent):
        if path.exists():
            if not path.is_file() or path.stat().st_size != len(content) or common.file_sha(path) != digest:
                raise ValueError('embedded audio cache corrupt; refusing a changed byte stream: '+str(path))
        else:
            temporary = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
            with temporary.open('wb') as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        if common.file_sha(path) != digest:
            raise ValueError('staged audio content differs from original parquet bytes')
    return dict(audio_source_kind=kind, audio_path_scope='output_input_cache',
                audio_relative=relative.as_posix(), encoded_sha256=digest), path


def describe(instance, row):
    from samsone356m_mesh_loop_depth.data import describe as native
    return native(instance, row)


def rotations(row):
    from samsone356m_mesh_second_loop.data import rotations as native
    return native(row)


def catalog(a):
    if a.benchmark == 'mmar':
        from samsone356m_mesh_mmar_analysis.data import catalog as native
        return native(a)
    from samsone_eval import data as official
    records, audit = official.official(a)
    parquet_before = common.file_sha(a.parquet)
    rows = []
    for sample in official.iterate(a, records):
        source, actual = stage_audio_source(a, sample)
        choices, answer = sample['choices'], sample['answer']
        matched = [j for j, c in enumerate(choices) if c.strip().lower() == answer.strip().lower()]
        rows.append(dict(row_index=sample['row_index'], id=sample['id'], question=sample['question'],
                         choices=choices, answer=answer, prompt=sample['prompt'],
                         gold_slot=matched[0] if len(matched) == 1 else None,
                         gold_status='unique' if len(matched) == 1 else 'ambiguous' if matched else 'unmapped',
                         task=sample['task'], difficulty=sample['difficulty'], official_record=sample['official_record'],
                         audio_payload_source=sample.get('audio_payload_source'), **source))
    if len(rows) != 1000 or len({r['id'] for r in rows}) != 1000:
        raise ValueError('all 1000 MMAU IDs required')
    if common.file_sha(a.parquet) != parquet_before:
        raise ValueError('MMAU parquet changed while traversing encoded inputs')
    audit = dict(audit, metadata_sha256=common.file_sha(a.metadata_json), parquet_sha256=parquet_before,
                 gold_status=dict(collections.Counter(r['gold_status'] for r in rows)),
                 slot_counts=dict(collections.Counter(str(len(r['choices'])) for r in rows)),
                 catalog_sha256=common.sha(rows), protocol='official1000_native_audio_prompt_letter_diagnostic',
                 audio_source_counts=dict(collections.Counter(r['audio_source_kind'] for r in rows)),
                 audio_path_scope_counts=dict(collections.Counter(r['audio_path_scope'] for r in rows)),
                 embedded_audio_policy='reader_original_encoded_bytes_staged_verbatim_in_output_cache_no_transcode')
    return rows, audit


class Union:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a, b):
        x, y = self.find(a), self.find(b)
        self.parent[max(x, y)] = min(x, y)


def components(metadata, donors=None):
    union = Union(len(metadata))
    seen = {}
    for i, m in enumerate(metadata):
        for kind in ('source_group', 'encoded_sha256'):
            key = (kind, m[kind])
            if key in seen:
                union.join(i, seen[key])
            seen[key] = i
    if donors is not None:
        for i, j in enumerate(donors):
            union.join(i, j)
    groups = collections.defaultdict(list)
    for i in range(len(metadata)):
        groups[union.find(i)].append(i)
    return list(groups.values())


def mmau_donors(rows, metadata):
    """Gold-blind source-group duration pairs, odd group count uses a triple.

    Pair source groups per task first; then choose the nearest-duration row in
    the paired group. Unlike historical MMAR this is not a row-level bijection.
    Source/byte overlap is excluded; repeated audio and donor edges remain in
    the same calibration fold and bootstrap component.
    """
    groups = components(metadata)
    owner = {i: g for g, ids in enumerate(groups) for i in ids}
    candidates = {}
    for task in sorted({r['task'] for r in rows}):
        bygroup = collections.defaultdict(list)
        for i, r in enumerate(rows):
            if r['task'] == task:
                bygroup[owner[i]].append(i)
        if len(bygroup) < 2:
            raise ValueError('not enough independent sources for task '+task)
        ordered = sorted(bygroup, key=lambda g: (sum(metadata[i]['valid_samples'] for i in bygroup[g])/len(bygroup[g]), common.sha((task, g))))
        batches = [ordered[i:i+2] for i in range(0, len(ordered), 2)]
        if len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        for batch in batches:
            for pos, g in enumerate(batch):
                partner = batch[(pos+1) % len(batch)]
                for i in bygroup[g]:
                    candidates[i] = bygroup[partner]
    donors = []
    for i, m in enumerate(metadata):
        choices = [j for j in candidates[i] if metadata[j]['encoded_sha256'] != m['encoded_sha256'] and owner[j] != owner[i]]
        if not choices:
            raise ValueError('no independent same-task donor')
        donors.append(min(choices, key=lambda j: (abs(math.log(metadata[j]['valid_samples']/m['valid_samples'])), common.sha((i, j)))))
    return donors, owner


def build_mmau_plan(a, rows):
    from samsone356m_mesh_second_loop.frontend import inspect_audio
    from samsone356m_mesh_l1424_mechanisms.data import source_key
    metadata = []
    for row in rows:
        value = dict(inspect_audio(audio_path(a, row)), source_group=source_key(row), audio_relative=row['audio_relative'])
        if value['encoded_sha256'] != row['encoded_sha256']:
            raise ValueError('MMAU bytes changed since catalog')
        metadata.append(value)
    donors, owner = mmau_donors(rows, metadata)
    groups = components(metadata, donors)
    if len(groups) < 5:
        raise ValueError('need at least five source/donor components for isolated calibration')
    groups.sort(key=lambda ids: (-len(ids), common.sha(ids)))
    sizes = [0]*5
    folds, labels = {}, {}
    for ids in groups:
        fold = min(range(5), key=lambda k: (sizes[k], k))
        label = common.sha(sorted(rows[i]['id'] for i in ids))
        sizes[fold] += len(ids)
        for i in ids:
            folds[i], labels[i] = fold, label
    result = []
    for i, m in enumerate(metadata):
        j = donors[i]
        error = abs(metadata[j]['valid_samples']-m['valid_samples'])/m['valid_samples']
        result.append(dict(m, row_index=i, original_source_key=m['source_group'], source_group='source_'+str(owner[i]), source_fold=folds[i],
                           dependency_component=labels[i], donor_row=j, donor_id=rows[j]['id'],
                           duration_relative_error=error, task=rows[i]['task'],
                           policy='same_task_source_paired_duration_nearest_v1_nonbijective'))
    return result


def verify_mmau_plan(rows, plan):
    if len(plan) != len(rows):
        raise ValueError('MMAU audio plan coverage differs')
    from samsone356m_mesh_l1424_mechanisms.data import source_key
    independent_sources = [dict(source_group=source_key(r), encoded_sha256=r['encoded_sha256']) for r in rows]
    groups = components(independent_sources)
    owners = {i: g for g, ids in enumerate(groups) for i in ids}
    for i, (r, m) in enumerate(zip(rows, plan)):
        j = m['donor_row']
        if type(j) is not int or not 0 <= j < len(rows) or j == i:
            raise ValueError('invalid donor index')
        d = plan[j]
        if (m['row_index'] != i or m['audio_relative'] != r['audio_relative'] or m['encoded_sha256'] != r['encoded_sha256']
                or m.get('original_source_key') != independent_sources[i]['source_group'] or m['source_group'] != 'source_'+str(owners[i])
                or m['donor_id'] != rows[j]['id'] or m['task'] != r['task'] or d['task'] != r['task']
                or m['source_group'] == d['source_group'] or m['encoded_sha256'] == d['encoded_sha256']
                or m['source_fold'] != d['source_fold'] or m['dependency_component'] != d['dependency_component']
                or not 0 < m['valid_samples'] <= 480000 or not 0 <= m['source_fold'] < 5):
            raise ValueError('invalid MMAU donor/source/fold identity')
        if m['valid_samples'] != min((m['source_frames']*16000+m['source_rate']-1)//m['source_rate'], 480000):
            raise ValueError('MMAU effective duration/header formula differs')
        error = abs(d['valid_samples']-m['valid_samples'])/m['valid_samples']
        if error != m['duration_relative_error']:
            raise ValueError('duration audit differs')
    # Recompute source/donor connectivity, including identical encoded bytes.
    for ids in components(plan, [m['donor_row'] for m in plan]):
        if len({plan[i]['source_fold'] for i in ids}) != 1 or len({plan[i]['dependency_component'] for i in ids}) != 1:
            raise ValueError('source/donor leakage across folds')
    return plan


def audio_path(a, row):
    # Rows without a scope are historical file-only fixtures/MMAR compatibility.
    scope = row.get('audio_path_scope', 'audio_root')
    relative = Path(row['audio_relative'])
    if scope == 'external_absolute':
        if not relative.is_absolute() or row.get('audio_source_kind') != 'file':
            raise ValueError('external source must be an explicit native file')
        return relative.resolve()
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('audio relative path escaped its declared scope')
    if scope == 'output_input_cache':
        if (row.get('audio_source_kind') != 'embedded_encoded_bytes'
                or relative.as_posix() != embedded_relative(row['encoded_sha256']).as_posix()):
            raise ValueError('embedded source/cache identity differs')
        root = (a.output_root/'_input_audio').resolve()
    elif scope in ('audio_root', 'dataset_dir'):
        root = getattr(a, scope).resolve()
    else:
        raise ValueError('unknown audio path scope: '+str(scope))
    path = (root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('audio path escaped declared root')
    return path


def prepare_plan(a, rows):
    if a.benchmark == 'mmar':
        from samsone356m_mesh_l1424_mechanisms.data import verify_plan
        candidates = [a.audio_plan_json] if a.audio_plan_json else [
            common.REMOTE/'outputs/RSmol/samsone356m_mesh_loop_depth_step4264_fp32_v1/reference/audio_plan.json',
            common.REMOTE/'outputs/RSmol/samsone356m_mesh_region_strength_step4264_fp32_v1/reference/audio_plan.json']
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError('canonical MMAR donor plan missing; pass --audio-plan-json (never silently re-pair)')
        plan = json.loads(path.read_text(encoding='utf-8'))
        verify_plan(rows, plan)
        if common.sha(plan) != CANONICAL_MMAR_SHA:
            raise ValueError('historical MMAR donor plan differs')
    else:
        from samsone356m_mesh_l1424_mechanisms.frontend import cache_lock
        path = a.audio_plan_json or a.output_root/'_plans/mmau_audio_plan.json'
        if a.audio_plan_json:
            plan = json.loads(path.read_text(encoding='utf-8'))
        else:
            with cache_lock(path.parent):
                if path.exists():
                    plan = json.loads(path.read_text(encoding='utf-8'))
                else:
                    plan = build_mmau_plan(a, rows)
                    common.write_json(path, plan)
        verify_mmau_plan(rows, plan)
    # A saved plan is admitted against current files, not just its own checksum.
    for row, meta in zip(rows, plan):
        path = audio_path(a, row)
        if path.stat().st_size != meta['encoded_bytes'] or common.file_sha(path) != meta['encoded_sha256']:
            raise ValueError('audio changed since the donor plan: '+row['id'])
    return plan
