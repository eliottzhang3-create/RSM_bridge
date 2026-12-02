"""Read-only cross-model input/protocol comparison with successful134M results."""
import json
from samsone_stage1 import common
from samsone_eval import arguments as reference


def check(a,catalog,key):
    paths=[a.reference_dir/name for name in ('run_config.json','input_catalog.json','evaluation_report.json')]
    for p in paths:
        if not p.is_file():raise FileNotFoundError(f'original134M comparison artifact missing: {p}; set --reference-root')
    config,original,report=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
    if (report.get('status')!='PASS' or report.get('rows_completed')!=1000
            or report.get('official_evaluation',{}).get('status')!='PASS'
            or report['official_evaluation'].get('reported_rows')!=1000):
        raise ValueError('reference must be successful original134M full1000 evaluation')
    expected=dict(benchmark=a.benchmark,protocol=reference.protocol('float32'),
                  metadata_sha256=common.file_sha(a.metadata_json),scorer_sha256=common.file_sha(a.evaluation_script),
                  prediction_key=key)
    for name,value in expected.items():
        if config.get(name)!=value:raise ValueError(f'original evaluation comparison differs: {name}')
    if len(original)!=1000 or len(catalog)!=1000:raise ValueError('both catalogs must cover1000')
    fields=('id','row_index','question','choices','answer','official_record','prompt','audio_source_kind','audio_source_sha256')
    for i,(old,new) in enumerate(zip(original,catalog)):
        differing=[field for field in fields if old.get(field)!=new.get(field)]
        if differing:raise ValueError(f'original evaluation input changed at row{i}: {differing}')
    return dict(status='PASS',reference_dir=str(a.reference_dir),rows=1000,reference_model='Samsone134M',model='Samsone356M',
        evaluation_settings_equal_except_model=True,metadata_equal=True,scorer_equal=True,prompt_order_audio_content_equal=True,
        checkpoint_equality_required=False,prefix_equality_required=False,
        reference_checkpoint_sha256_recorded=config.get('checkpoint_sha256'),
        reference_artifacts={p.name:common.file_sha(p) for p in paths})
