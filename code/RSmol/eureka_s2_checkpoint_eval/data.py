"""Unmodified full1000/full3000 readers; only persist mount-portable paths."""
from pathlib import Path
from eureka_audio import common
from . import registry


def module(a):
    if a.benchmark=='adqa':from samsone356m_adqa_eval import data as selected
    else:from samsone_eval import data as selected
    return selected


def portable(a,row):
    result=dict(row)
    if a.benchmark=='adqa' or row.get('audio_source_kind')!='file':return result
    actual=Path(row['audio_path']).resolve()
    for scope in ('audio_root','dataset_dir'):
        root=getattr(a,scope,None)
        if root and actual.is_relative_to(root.resolve()):
            result.update(audio_path=actual.relative_to(root.resolve()).as_posix(),audio_path_scope=scope)
            return result
    return dict(result,audio_path=str(actual),audio_path_scope='external_absolute')


def assets(a):
    value=dict(metadata_sha256=common.file_sha(a.metadata_json))
    if a.benchmark=='adqa':
        from samsone356m_adqa_eval.scoring import POLICY
        value['scoring_policy']=POLICY
    else:value['scorer_sha256']=common.file_sha(a.evaluation_script)
    if a.parquet:value['parquet_sha256']=common.file_sha(a.parquet)
    return value


def prepare(a):
    records,audit,catalog=module(a).prepare(a)
    catalog=[portable(a,row) for row in catalog]
    if (len(catalog)!=registry.ROWS[a.benchmark] or len({r['id'] for r in catalog})!=len(catalog)
            or [r['row_index'] for r in catalog]!=list(range(len(catalog)))):
        raise ValueError('complete original cohort/order required')
    # The fixed-order builder is the same question + a) choice format as S2.
    # No eureka_eval.prompt import: it appends a reply-only instruction.
    return records,dict(audit,catalog_sha256=common.sha(catalog),assets=assets(a)),catalog


def iterate(a,records):
    yield from module(a).iterate(a,records)


def describe(a,sample):
    return portable(a,module(a).describe(sample))


def paths(sample):
    from samsone_stage1.dataset import paths as original
    return original(sample)
