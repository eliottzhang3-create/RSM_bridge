"""Read-only comparison against the previously successful original evaluation."""
import json
from samsone_stage1 import common
from samsone_eval import arguments as reference


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def check(a,catalog,key,*,initial_sha256=None):
    folder=a.reference_dir
    paths=[folder/name for name in ('run_config.json','input_catalog.json','evaluation_report.json')]
    for p in paths:
        if not p.is_file():raise FileNotFoundError(f'original successful evaluation comparison artifact missing: {p}; --reference-root must contain mmau/ and mmar/')
    config,original,report=map(load,paths)
    if (report.get('status')!='PASS' or report.get('rows_completed')!=1000
            or report.get('official_evaluation',{}).get('status')!='PASS'
            or report['official_evaluation'].get('reported_rows')!=1000):
        raise ValueError('reference is not a successful original full1000 evaluation')
    expected=dict(benchmark=a.benchmark,protocol=reference.protocol('float32'),metadata_sha256=common.file_sha(a.metadata_json),
                  scorer_sha256=common.file_sha(a.evaluation_script),prediction_key=key)
    for name,value in expected.items():
        if config.get(name)!=value:raise ValueError(f'original evaluation comparison differs: {name}')
    if initial_sha256 is None:initial_sha256=common.file_sha(a.initial_checkpoint)
    if config.get('checkpoint_sha256')!=initial_sha256:raise ValueError('reference checkpoint is not the original Samsone initialization')
    if len(original)!=1000 or len(catalog)!=1000:raise ValueError('both input catalogs must cover1000')
    fields=('id','row_index','question','choices','answer','official_record','prompt','audio_source_kind','audio_source_sha256')
    # Mount aliases may change an absolute audio_path while encoded content,
    # question/order and every model-relevant input remain the same.
    for i,(old,new) in enumerate(zip(original,catalog)):
        differing=[f for f in fields if old.get(f)!=new.get(f)]
        if differing:raise ValueError(f'original evaluation input changed at row{i}: {differing}')
    return dict(status='PASS',reference_dir=str(folder),original_rows=1000,rows=1000,
                protocol_equal=True,metadata_equal=True,scorer_equal=True,prompt_order_audio_content_equal=True,
                initial_checkpoint_equal=True,reference_artifacts={p.name:common.file_sha(p) for p in paths})
