"""Read-only verification of complete four-rank coverage and selected108 journals."""
from samsone_stage1 import common
from . import config,inputs,storage


def collect(folder):
    binding=inputs.read(folder/'run_config.json');manifest=inputs.verify(inputs.read(folder/'input_manifest.json'))
    if (binding['protocol']!=config.protocol() or binding['conditions']!=config.conditions() or binding['workers']!=config.WORLD
            or binding['manifest_sha256']!=manifest['manifest_sha256'] or binding['rows']!=len(manifest['records'])):
        raise ValueError('saved experiment protocol/manifest differs')
    samples={};uuids=[];controls=[];reports=[]
    for rank in range(config.WORLD):
        sub=folder/'ranks'/f'rank{rank:02d}';report=inputs.read(sub/'worker_report.json')
        control=inputs.read(sub/'controls.json')
        if (report.get('status')!='PASS' or report.get('rank')!=rank or report.get('state_unchanged') is not True
                or report.get('experiment_sha256')!=common.sha(binding)
                or report.get('raw_sha256')!=common.file_sha(sub/'samples.jsonl')
                or report.get('controls_sha256')!=common.file_sha(sub/'controls.json')
                or control.get('status')!='PASS' or control.get('experiment_sha256')!=common.sha(binding)):
            raise ValueError('rank status/state/identity/checksum failed: '+str(rank))
        if inputs.read(sub/'run_config.json')!=dict(experiment_sha256=common.sha(binding),rank=rank):raise ValueError('rank ownership differs')
        cursor=storage.read_complete(sub/'samples.jsonl',manifest['records'],rank)
        selected=sum(v['baseline']['selected'] for v in cursor.samples.values())
        if (report['rows']!=cursor.sequence or report['questions']!=len(cursor.samples) or report['selected']!=selected
                or report['patches']!=selected*108 or report['indices']!=[r['row_index'] for r in manifest['records'][rank::config.WORLD]]):
            raise ValueError('rank summary coverage differs')
        if not report.get('gpu_uuid') or set(samples)&set(cursor.samples):raise ValueError('missing GPU UUID or overlapping rank questions')
        samples.update(cursor.samples);uuids.append(report['gpu_uuid']);controls.append(control);reports.append(report)
    if len(samples)!=len(manifest['records']) or len(set(uuids))!=config.WORLD:raise ValueError('incomplete questions or GPUs not distinct')
    return binding,manifest,[samples[i] for i in range(len(samples))],uuids,controls,reports
