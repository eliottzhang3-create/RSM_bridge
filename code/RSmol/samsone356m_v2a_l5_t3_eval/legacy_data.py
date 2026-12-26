"""Dispatch unchanged full benchmark readers, source audits and raw scoring."""
import contextlib
from pathlib import Path
from samsone_stage1 import common, dataset
from samsone_eval import data as official_data, scoring as official_score
from samsone356m_adqa_eval import data as adqa_data, scoring as adqa_score
from samsone356m_s2_eval import comparison
from . import registry

CATALOG_PATH_POLICY = 'resolved_audio_root_or_dataset_relative_path_with_encoded_content_sha256_v1'


def portable_record(a, row):
    """Persist logical audio location; actual mount paths stay transient.

    Keep the complete relative path, source kind, metadata and encoded-content
    hash. No basename-only matching, audio substitution or change to decoding.
    Files outside both configured roots retain their absolute identity.
    ADQA already persists dataset-relative paths and is unchanged.
    """
    result = dict(row)
    if a.benchmark == 'adqa' or row.get('audio_source_kind') != 'file':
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


def module(a):
    return adqa_data if a.benchmark == 'adqa' else official_data


def assets(a):
    value = dict(metadata_sha256=common.file_sha(a.metadata_json))
    if a.benchmark != 'adqa':
        value['scorer_sha256'] = common.file_sha(a.evaluation_script)
    else:
        value['scoring_policy'] = adqa_score.POLICY
    return value


def prepare(a):
    records, audit, catalog = module(a).prepare(a)
    audit = dict(audit)
    if len(catalog) != registry.ROWS[a.benchmark]:
        raise ValueError('full original benchmark coverage required')
    if a.benchmark != 'adqa':
        key = official_score.prediction_key(a.evaluation_script)
        audit['comparison'] = comparison.check(a, catalog, key)
        audit['comparison'].pop('evaluation_settings_equal_except_model', None)
        audit['comparison'].update(input_prompt_audio_scoring_equal=True,
            generation_execution_equal=False,
            generation_execution_difference='reference native HF cached; current explicit full-prefix no-cache greedy',
            current_use_cache=False)
        # Compare original metadata/content against the established reference
        # first. Its contract intentionally excludes mount-specific audio_path.
        audit['legacy_absolute_catalog_sha256'] = common.sha(catalog)
        catalog = [portable_record(a, row) for row in catalog]
        audit['catalog_path_policy'] = CATALOG_PATH_POLICY
    audit.update(catalog_sha256=common.sha(catalog), assets=assets(a))
    audit['assets_sha256'] = common.sha(audit['assets'])
    return records, audit, catalog


def iterate(a, records):
    return module(a).iterate(a, records)


def describe(a, sample):
    return portable_record(a, module(a).describe(sample))


@contextlib.contextmanager
def paths(sample):
    with dataset.paths(sample) as result:
        yield result


def score(a, records, catalog, rows):
    return adqa_score.run(a.output_dir, catalog, rows) if a.benchmark == 'adqa' else official_score.run(a, records, rows)
