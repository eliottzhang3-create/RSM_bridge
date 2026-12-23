"""Native prompts, actual BPE ownership, and benchmark-specific donor admission."""
import collections
import hashlib
import json
import math
from pathlib import Path
from samsone_stage1 import common

CANONICAL_MMAR_SHA = 'ce5920e8d0677ae3eac2dfb2307fbea5731bbe52e8cc5887ad2467158e334788'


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
    rows = []
    for sample in official.iterate(a, records):
        if sample.get('audio_source_kind') != 'file':
            raise ValueError('MMAU needs the already prepared official audio files; no embedded-audio substitution')
        actual = Path(sample['audio_path']).resolve()
        relative = actual.relative_to(a.audio_root.resolve()).as_posix()
        choices, answer = sample['choices'], sample['answer']
        matched = [j for j, c in enumerate(choices) if c.strip().lower() == answer.strip().lower()]
        rows.append(dict(row_index=sample['row_index'], id=sample['id'], question=sample['question'],
                         choices=choices, answer=answer, prompt=sample['prompt'],
                         gold_slot=matched[0] if len(matched) == 1 else None,
                         gold_status='unique' if len(matched) == 1 else 'ambiguous' if matched else 'unmapped',
                         task=sample['task'], difficulty=sample['difficulty'], official_record=sample['official_record'],
                         audio_relative=relative, encoded_sha256=sample['audio_source_sha256']))
    if len(rows) != 1000 or len({r['id'] for r in rows}) != 1000:
        raise ValueError('all 1000 MMAU IDs required')
    audit = dict(audit, metadata_sha256=common.file_sha(a.metadata_json), parquet_sha256=common.file_sha(a.parquet),
                 gold_status=dict(collections.Counter(r['gold_status'] for r in rows)),
                 slot_counts=dict(collections.Counter(str(len(r['choices'])) for r in rows)),
                 catalog_sha256=common.sha(rows), protocol='official1000_native_audio_prompt_letter_diagnostic')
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
    path = (a.audio_root/row['audio_relative']).resolve()
    if not path.is_relative_to(a.audio_root.resolve()):
        raise ValueError('audio path escaped root')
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
