"""Dispatch unchanged full benchmark readers, source audits and raw scoring."""
import contextlib
from pathlib import Path
from samsone_stage1 import common, dataset
from samsone_eval import data as official_data, scoring as official_score
from samsone356m_s2_eval import comparison
from . import registry

CATALOG_PATH_POLICY = 'resolved_audio_root_or_dataset_relative_path_with_encoded_content_sha256_v1'


def portable_record(a, row):
    """Persist logical audio location; actual mount paths stay transient.

    Keep the complete relative path, source kind, metadata and encoded-content
    hash. No basename-only matching, audio substitution or change to decoding.
    Files outside both configured roots retain their absolute identity.
    """
    result = dict(row)
    if row.get('audio_source_kind') != 'file':
        return result
    actual = Path(row['audio_path']).resolve()
    for scope in ('audio_root', 'dataset_dir'):
        root = getattr(a, scope, None)
        if root is None:
            continue
        root = Path(root).resolve()
        if actual.is_relative_to(root):
            result.update(audio_path=actual.relative_to(root).as_posix(), audio_path_scope=scope)
            return result
    result.update(audio_path=str(actual), audio_path_scope='external_absolute')
    return result


class AdmissionError(ValueError):
    def __init__(self, phase, errors):
        self.phase, self.errors = phase, errors
        super().__init__(f'{phase}: {len(errors)} input admission errors: {errors[:5]}')


def assets(a):
    return dict(metadata_sha256=common.file_sha(a.metadata_json),
                scorer_sha256=common.file_sha(a.evaluation_script))


def prepare(a):
    records, audit, catalog = official_data.prepare(a)
    audit = dict(audit)
    if len(catalog) != registry.ROWS[a.benchmark]:
        raise ValueError('full original benchmark coverage required')
    key = official_score.prediction_key(a.evaluation_script)
    audit['comparison'] = comparison.check(a, catalog, key)
    # Compare original reference inputs before making paths mount-independent.
    audit['legacy_absolute_catalog_sha256'] = common.sha(catalog)
    catalog = [portable_record(a, row) for row in catalog]
    audit['catalog_path_policy'] = CATALOG_PATH_POLICY
    audit.update(catalog_sha256=common.sha(catalog), assets=assets(a))
    audit['assets_sha256'] = common.sha(audit['assets'])
    return records, audit, catalog


def iterate(a, records):
    return official_data.iterate(a, records)


def describe(a, sample):
    return portable_record(a, official_data.describe(sample))


@contextlib.contextmanager
def paths(sample):
    with dataset.paths(sample) as result:
        yield result


def score(a, records, catalog, rows):
    return official_score.run(a, records, rows)
