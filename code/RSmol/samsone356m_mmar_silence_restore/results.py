"""Portable CPU read-only completion and artifact authority; source audio is not needed."""
import json
from samsone_stage1 import common
from . import config,inputs,storage,selection,metrics


def collect(folder):
    binding=inputs.read(folder/'run_config.json');manifest=inputs.verify(inputs.read(folder/'input_manifest.json'))
    if binding['protocol']!=config.protocol() or binding['rows']!=len(manifest['records']) or binding['manifest_sha256']!=manifest['manifest_sha256']:
        raise ValueError('experiment protocol/input binding differs')
    sub=folder/'worker';report=inputs.read(sub/'worker_report.json');rows=storage.load_rows(sub,manifest['records'],complete=True)
    selected=sum(r['eligible'] for r in rows);cohort=selection.cohort(manifest['records'],rows,common.sha(binding))
    if (report.get('status')!='PASS' or report.get('state_unchanged') is not True or report.get('experiment_sha256')!=common.sha(binding)
            or report.get('rows')!=config.ROWS or report.get('selected')!=selected or report.get('exits')!=6*len(rows)+7*selected or not report.get('gpu_uuid')
            or report.get('questions_sha256')!=common.file_sha(sub/'questions.jsonl') or report.get('progress_sha256')!=common.file_sha(sub/'progress.jsonl')
            or report.get('selection_sha256')!=cohort['sha256'] or report.get('selection_status')!=cohort['status'] or inputs.read(sub/'selection.json')!=cohort):
        raise ValueError('worker coverage/status/selection/checksum/state differs')
    if inputs.read(sub/'run_config.json')!=dict(experiment_sha256=common.sha(binding),worker=0):raise ValueError('worker ownership differs')
    if report['artifact_inventory_sha256']!=common.sha([r['artifact'] for r in rows]):raise ValueError('artifact inventory differs')
    progress=[]
    with (sub/'progress.jsonl').open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):raise ValueError('incomplete progress')
            progress.append(json.loads(line))
    if progress!=[storage.Journal.event(r) for r in rows]:raise ValueError('progress/raw mismatch')
    return binding,manifest,rows,report


def iterate(folder,binding,manifest,rows):
    for record,row in zip(manifest['records'],rows):
        path=folder/'worker'/row['artifact']['path']
        if common.file_sha(path)!=row['artifact']['sha256']:raise ValueError('logits checksum differs: '+row['id'])
        z=storage.read_artifact(path,record,row['eligible'],common.sha(binding))
        exits={name:metrics.actual(z[i],record) for i,name in enumerate(config.names(row['eligible']))}
        error=0.;top1=True
        for name,current in exits.items():
            saved=row['exits'][name]
            if saved['valid_slots']!=current['valid_slots'] or saved['label_logits']!=current['label_logits']:raise ValueError('saved labels/logits differ from artifact')
            top1=top1 and saved['predicted_slot']==current['predicted_slot'] and saved['correct']==current['correct']
            for key,value in current.items():
                if isinstance(value,(int,float)) and not isinstance(value,bool):error=max(error,abs(value-saved[key]))
        if selection.eligible(exits)!=row['eligible']:raise ValueError('authoritative logits selection differs')
        yield record,row,exits,dict(max_abs_metric_error=error,top1_equal=top1)
