"""Require the same full1000 inputs and settings as successful native evals."""
import json
from samsone_stage1 import common
from samsone_eval import arguments as original
from samsone356m_eval import arguments as native356


def check(a, catalog, key):
    paths = [a.reference_dir/name for name in ('run_config.json', 'input_catalog.json', 'evaluation_report.json')]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f'comparison artifact missing: {p}; set --reference-root to successful native results')
    config, old, report = [json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    if (report.get('status') != 'PASS' or report.get('rows_completed') != 1000
            or report.get('official_evaluation', {}).get('status') != 'PASS'
            or report['official_evaluation'].get('reported_rows') != 1000):
        raise ValueError('reference must be a successful native full1000 evaluation')
    if config.get('protocol') not in (original.protocol('float32'), native356.protocol('float32')):
        raise ValueError('reference protocol differs from original FP32 native generation')
    expected = dict(benchmark=a.benchmark, metadata_sha256=common.file_sha(a.metadata_json),
                    scorer_sha256=common.file_sha(a.evaluation_script), prediction_key=key)
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError(f'original evaluation comparison differs: {name}')
    if len(old) != 1000 or len(catalog) != 1000:
        raise ValueError('both catalogs must cover1000')
    fields = ('id', 'row_index', 'question', 'choices', 'answer', 'official_record', 'prompt',
              'audio_source_kind', 'audio_source_sha256')
    for i, (before, after) in enumerate(zip(old, catalog)):
        differing = [field for field in fields if before.get(field) != after.get(field)]
        if differing:
            raise ValueError(f'original evaluation input changed at row{i}: {differing}')
    return dict(status='PASS', reference_dir=str(a.reference_dir), rows=1000,
                reference_model=config['protocol']['model'], model='Samsone134M_SPRI4',
                evaluation_settings_equal_except_model=True, prompt_order_audio_content_equal=True,
                checkpoint_equality_required=False, prefix_equality_required=False,
                reference_artifacts={p.name:common.file_sha(p) for p in paths})
