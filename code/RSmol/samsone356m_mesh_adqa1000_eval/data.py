"""Unchanged readers plus checkpoint-bound ADQA1000 partition metadata."""
from contextlib import contextmanager
from samsone_stage1 import common
from samsone356m_adqa_eval.data import AdmissionError as LegacyAdmissionError
from . import registry, legacy_data, pro_data, adqa_partition, scoring

AdmissionError=pro_data.AdmissionError
ADMISSION_ERRORS=(AdmissionError,LegacyAdmissionError)


def module(a):return pro_data if a.benchmark==registry.BENCHMARK else legacy_data


def assets(a):
    value=module(a).assets(a)
    if a.benchmark=='adqa':value.update(adqa_partition.assets(a))
    return value


def prepare(a):
    records,audit,catalog=module(a).prepare(a)
    if a.benchmark=='adqa':
        audit=dict(audit,adqa_partition=adqa_partition.prepare(a,catalog))
        audit.update(assets=assets(a));audit['assets_sha256']=common.sha(audit['assets'])
    return records,audit,catalog


def verify_model_binding(a,model,audit):
    if a.benchmark=='adqa':adqa_partition.bind_checkpoint(model['s2_restore'],audit['adqa_partition'])


def iterate(a,records,catalog):
    if a.benchmark==registry.BENCHMARK:yield from catalog
    else:yield from legacy_data.iterate(a,records)


def describe(a,sample):return sample if a.benchmark==registry.BENCHMARK else legacy_data.describe(a,sample)


@contextmanager
def paths(a,sample):
    if a.benchmark==registry.BENCHMARK:
        with pro_data.paths(a,sample) as value:yield value
    else:
        with legacy_data.paths(sample) as value:yield value


def score(a,records,catalog,rows):
    result=module(a).score(a,records,catalog,rows)
    if a.benchmark=='adqa':
        import json
        config=json.loads((a.output_dir/'run_config.json').read_text(encoding='utf-8'))
        partition=adqa_partition.read(a.output_dir,catalog,config)
        result['adqa_partition']=scoring.calculate('adqa',catalog,rows,partition)['adqa_partition']
        common.write_json(a.output_dir/'adqa_split_metrics.json',result['adqa_partition'])
    return result
