"""Read-only completion and per-condition FP32 artifact checks, no Torch/audio required."""
import json
from samsone_stage1 import common
from . import config,inputs,storage,metrics


def collect(folder):
    binding=inputs.read(folder/'run_config.json');manifest=inputs.verify(inputs.read(folder/'input_manifest.json'))
    if binding['protocol']!=config.protocol() or binding['rows']!=len(manifest['records']) or binding['manifest_sha256']!=manifest['manifest_sha256']:
        raise ValueError('experiment protocol/input binding differs')
    sub=folder/'worker';report=inputs.read(sub/'worker_report.json')
    if (report.get('status')!='PASS' or report.get('state_unchanged') is not True or report.get('experiment_sha256')!=common.sha(binding)
            or report.get('rows')!=config.ROWS or report.get('condition_records')!=7*config.ROWS or report.get('exits')!=21*config.ROWS or not report.get('gpu_uuid')
            or report.get('conditions_sha256')!=common.file_sha(sub/'conditions.jsonl') or report.get('progress_sha256')!=common.file_sha(sub/'progress.jsonl')):
        raise ValueError('worker coverage/status/checksum/state differs')
    if inputs.read(sub/'run_config.json')!=dict(experiment_sha256=common.sha(binding),worker=0):raise ValueError('worker ownership differs')
    rows=storage.load_rows(sub,manifest['records'],complete=True)
    if report['artifact_inventory_sha256']!=common.sha([r['artifact'] for r in rows]):raise ValueError('artifact inventory differs')
    progress=[]
    with (sub/'progress.jsonl').open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):raise ValueError('incomplete progress')
            progress.append(json.loads(line))
    if progress!=[storage.Journal.event(r) for r in rows]:raise ValueError('progress/raw mismatch')
    return binding,manifest,rows,report


def iterate(folder,binding,manifest,rows):
    sub=folder/'worker'
    for i,row in enumerate(rows):
        record=manifest['records'][i//7];path=sub/row['artifact']['path']
        if common.file_sha(path)!=row['artifact']['sha256']:raise ValueError('logits checksum differs: '+row['id'])
        z=storage.read_artifact(path,record,row['condition'],common.sha(binding))
        exits={name:metrics.actual(z[t],record) for t,name in enumerate(config.EXITS)}
        error=0.;top1=True
        for name in config.EXITS:
            saved,current=row['exits'][name],exits[name]
            if saved['valid_slots']!=current['valid_slots'] or saved['label_logits']!=current['label_logits']:raise ValueError('saved labels/logits differ from artifact')
            top1=top1 and saved['predicted_slot']==current['predicted_slot'] and saved['correct']==current['correct']
            for key,value in current.items():
                if isinstance(value,(int,float)) and not isinstance(value,bool):error=max(error,abs(value-saved[key]))
        yield record,row,exits,dict(max_abs_metric_error=error,top1_equal=top1)
