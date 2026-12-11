"""Atomic FP32 artifacts precede durable sample/progress rows; complete corruption fails."""
import json
import os
from pathlib import Path
import numpy as np
from . import contract, io


def artifact_identity(record, experiment):
    return dict(row_index=record['row_index'], sample_key=record['sample_key'],
        record_sha256=record['record_sha256'], experiment_sha256=experiment, exits=list(contract.EXITS))


def load_artifact(path, record, experiment):
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != {'logits', 'identity'}:
            raise ValueError('unexpected logits artifact inventory')
        if json.loads(str(saved['identity'].item())) != artifact_identity(record, experiment):
            raise ValueError('logits artifact belongs to another sample/experiment')
        z = saved['logits']
    if z.shape != (3, contract.VOCAB) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError('invalid full-vocabulary FP32 artifact')
    return z


def save_artifact(folder, record, experiment, z):
    z = np.asarray(z)
    if z.shape != (3, contract.VOCAB) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError('invalid produced logits')
    path = folder / 'logits' / f'{record["row_index"]:04d}.npz'
    path.parent.mkdir(parents=True, exist_ok=True)
    orphan = None
    if path.exists():
        old = load_artifact(path, record, experiment)
        orphan = dict(recomputed=True, exact=bool(np.array_equal(old, z)),
            max_abs_error=float(np.max(np.abs(old.astype(np.float64)-z.astype(np.float64)))))
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, logits=z,
            identity=np.array(json.dumps(artifact_identity(record, experiment), sort_keys=True)))
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)
    io.sync_directory(path.parent)
    return dict(path=path.relative_to(folder).as_posix(), sha256=io.file_sha(path), orphan=orphan)


def validate(row, record, experiment):
    if (row.get('row_index') != record['row_index'] or row.get('sample_key') != record['sample_key']
            or row.get('record_sha256') != record['record_sha256']
            or row.get('experiment_sha256') != experiment
            or row.get('sha256') != io.digest({k: v for k, v in row.items() if k != 'sha256'})
            or row['artifact']['path'] != f'logits/{record["row_index"]:04d}.npz'
            or set(row.get('exits', {})) != set(contract.EXITS)):
        raise ValueError('saved sample identity/checksum/order differs')
    audit = row['audit']
    expected = dict(shared_blocks=49, coda_blocks=21, total_formal_blocks=70,
        gate_after=[25, 37, 49], final_norm_calls=3, head_calls=3,
        numeric_control_policy='diagnostic_only_no_thresholds')
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError('saved extraction graph differs')
    if (record['row_index'] < 12) != bool(audit.get('controls')):
        raise ValueError('first12 independent T3 controls missing/unexpected')
    return row


class Journal:
    def __init__(self, folder, records, experiment, repair=True):
        self.folder, self.records, self.experiment = Path(folder), records, experiment
        self.path = self.folder / 'questions.jsonl'
        self.progress = self.folder / 'progress.jsonl'
        self.rows = io.lines(self.path, repair)
        if len(self.rows) > len(records):
            raise ValueError('more durable rows than fixed sample')
        for i, row in enumerate(self.rows):
            validate(row, records[i], experiment)
            path = self.folder / row['artifact']['path']
            if io.file_sha(path) != row['artifact']['sha256']:
                raise ValueError('complete logits artifact checksum differs')
            load_artifact(path, records[i], experiment)
        progress = io.lines(self.progress, repair)
        if len(progress) > len(self.rows) or any(p != self.event(self.rows[i]) for i, p in enumerate(progress)):
            raise ValueError('progress exceeds/conflicts with durable sample rows')
        if repair:
            for row in self.rows[len(progress):]:
                io.append(self.progress, self.event(row))
        elif len(progress) != len(self.rows):
            raise ValueError('incomplete progress; resume extraction to repair before analysis')

    @staticmethod
    def event(row):
        return {k: row[k] for k in ('row_index', 'sample_key', 'sha256')}

    def append(self, record, logits, exits, audit):
        if record['row_index'] != len(self.rows):
            raise ValueError('samples must commit in frozen draw order')
        artifact = save_artifact(self.folder, record, self.experiment, logits)
        row = dict(row_index=record['row_index'], sample_key=record['sample_key'],
            record_sha256=record['record_sha256'], experiment_sha256=self.experiment,
            artifact=artifact, exits=exits, audit=audit)
        row['sha256'] = io.digest(row)
        validate(row, record, self.experiment)
        io.append(self.path, row)
        self.rows.append(row)
        io.append(self.progress, self.event(row))
