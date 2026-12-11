"""CPU read-only completion admission; logits are checked and read one question at a time."""
from samsone_stage1 import common
from . import config,inputs,storage,metrics


def collect(folder):
    binding=inputs.read(folder/'run_config.json');manifest=inputs.verify(inputs.read(folder/'input_manifest.json'))
    if binding['protocol']!=config.protocol() or binding['rows']!=len(manifest['records']) or binding['manifest_sha256']!=manifest['manifest_sha256']:
        raise ValueError('experiment protocol/input binding differs')
    sub=folder/'worker';report=inputs.read(sub/'worker_report.json')
    if (report.get('status')!='PASS' or report.get('state_unchanged') is not True or report.get('experiment_sha256')!=common.sha(binding)
            or report.get('rows')!=config.ROWS or report.get('exits')!=3*config.ROWS or not report.get('gpu_uuid')
            or report.get('questions_sha256')!=common.file_sha(sub/'questions.jsonl')
            or report.get('progress_sha256')!=common.file_sha(sub/'progress.jsonl')):
        raise ValueError('worker coverage/status/checksum/state differs')
    if inputs.read(sub/'run_config.json')!=dict(experiment_sha256=common.sha(binding),worker=0):raise ValueError('worker ownership differs')
    rows=storage.load_rows(sub,manifest['records'],complete=True)
    if report['artifact_inventory_sha256']!=common.sha([r['artifact'] for r in rows]):raise ValueError('artifact inventory differs')
    progress=[]
    with (sub/'progress.jsonl').open('rb') as stream:
        import json
        for line in stream:
            if not line.endswith(b'\n'):raise ValueError('incomplete progress')
            progress.append(json.loads(line))
    if progress!=[storage.Journal.event(r) for r in rows]:raise ValueError('progress/raw mismatch')
    return binding,manifest,rows,report


def iterate(folder,binding,manifest,rows):
    sub=folder/'worker'
    for record,row in zip(manifest['records'],rows):
        path=sub/row['artifact']['path']
        if common.file_sha(path)!=row['artifact']['sha256']:raise ValueError('logits checksum differs: '+row['id'])
        z=storage.read_artifact(path,record,common.sha(binding))
        exits={name:metrics.actual(z[t],record) for t,name in enumerate(config.EXITS)}
        # FP64 reductions may differ across existing NumPy builds. The immutable
        # full FP32 artifact is authoritative; numerical differences are reported,
        # not used as arbitrary acceptance thresholds for portable CPU analysis.
        error=0.;top1=True
        for name in config.EXITS:
            saved,current=row['exits'][name],exits[name]
            if saved['valid_slots']!=current['valid_slots'] or saved['label_logits']!=current['label_logits']:
                raise ValueError('saved labels/logits differ from artifact: '+row['id'])
            top1=top1 and saved['predicted_slot']==current['predicted_slot'] and saved['correct']==current['correct']
            for key,value in current.items():
                if isinstance(value,(int,float)) and not isinstance(value,bool):error=max(error,abs(value-saved[key]))
        yield record,row,z,dict(max_abs_metric_error=error,top1_equal=top1)
