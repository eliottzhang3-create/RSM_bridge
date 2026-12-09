"""Dispatch unchanged full benchmark readers, source audits and raw scoring."""
import contextlib
from samsone_stage1 import common, dataset
from samsone_eval import data as official_data, scoring as official_score
from samsone356m_adqa_eval import data as adqa_data, scoring as adqa_score
from samsone356m_s2_eval import comparison
from . import registry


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
    audit.update(catalog_sha256=common.sha(catalog), assets=assets(a))
    audit['assets_sha256'] = common.sha(audit['assets'])
    return records, audit, catalog


def iterate(a, records):
    return module(a).iterate(a, records)


def describe(a, sample):
    return module(a).describe(sample)


@contextlib.contextmanager
def paths(sample):
    with dataset.paths(sample) as result:
        yield result


def score(a, records, catalog, rows):
    return adqa_score.run(a.output_dir, catalog, rows) if a.benchmark == 'adqa' else official_score.run(a, records, rows)
