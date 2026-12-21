"""Task adapters preserve old readers/scorers; transient paths are never identities."""
from contextlib import contextmanager
from samsone356m_adqa_eval.data import AdmissionError as LegacyAdmissionError
from . import registry, legacy_data, pro_data

AdmissionError=pro_data.AdmissionError
ADMISSION_ERRORS=(AdmissionError,LegacyAdmissionError)


def module(a):return pro_data if a.benchmark==registry.BENCHMARK else legacy_data
def assets(a):return module(a).assets(a)
def prepare(a):return module(a).prepare(a)


def iterate(a,records,catalog):
    if a.benchmark==registry.BENCHMARK:
        yield from catalog
    else:
        yield from legacy_data.iterate(a,records)


def describe(a,sample):
    return sample if a.benchmark==registry.BENCHMARK else legacy_data.describe(a,sample)


@contextmanager
def paths(a,sample):
    if a.benchmark==registry.BENCHMARK:
        with pro_data.paths(a,sample) as value:yield value
    else:
        with legacy_data.paths(sample) as value:yield value


def score(a,records,catalog,rows):return module(a).score(a,records,catalog,rows)
