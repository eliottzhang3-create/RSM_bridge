"""One isolated card per worker; contiguous per-rank sample/condition journal."""
import json
import os
import sys
import time
import traceback
from samsone_stage1 import common
from . import config,arguments,inputs,storage,metrics


def device_binding(env):
    rank,local,world,local_world=(int(env[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE'))
    devices=[v.strip() for v in env.get('CUDA_VISIBLE_DEVICES',','.join(map(str,range(config.WORLD)))).split(',')]
    if (world!=config.WORLD or local_world!=config.WORLD or rank!=local or not 0<=rank<config.WORLD or
            len(devices)!=config.WORLD or len(set(devices))!=config.WORLD or any(not v or v=='-1' for v in devices)):
        raise ValueError(f'{config.WORLD} distinct scheduler-visible GPUs and local workers required')
    return rank,devices[rank]


def run_samples(a,rank,runtime,manifest,expected,folder):
    records=manifest['records'];conditions=config.conditions(a.window_width)
    journal=storage.Journal(folder,records,conditions,rank)
    reused=len(journal.rows);calls=0
    controls_path=folder/'controls.json'
    controls=inputs.read(controls_path) if controls_path.exists() else None
    if controls is not None and (controls.get('status')!='PASS' or controls.get('experiment_sha256')!=common.sha(expected)):
        raise ValueError('saved controls identity/status differs')
    for record in records[rank::config.WORLD]:
        first=(record['index']//config.WORLD)*len(conditions)
        if len(journal.rows)>=first+len(conditions):continue
        print(json.dumps(dict(event='KNOCKOUT_SAMPLE_BEGIN',rank=rank,index=record['index'],id=record['id'])),flush=True)
        value=runtime.prefix(record)
        if controls is None:
            try:controls=dict(runtime.controls(value,record),experiment_sha256=common.sha(expected),index=record['index'])
            except Exception as exc:
                common.write_json(controls_path,dict(status='FAILED',experiment_sha256=common.sha(expected),error=repr(exc),traceback=traceback.format_exc()))
                raise
            common.write_json(controls_path,controls)
            print(json.dumps(dict(event='KNOCKOUT_NUMERIC_DIAGNOSTICS',rank=rank,index=record['index'],
                                  numeric_control_policy='diagnostic_only_no_thresholds',
                                  native_reference_status=controls.get('native_reference_status'),
                                  native_max_abs_error=controls.get('native_max_abs_error'),
                                  native_top1_equal=controls.get('native_top1_equal'))),flush=True)
        started=time.monotonic()
        for j,condition in enumerate(conditions):
            if first+j<len(journal.rows):continue
            logits,audit=runtime.forward(value,record,condition);calls+=1
            journal.append(record,condition,metrics.decision(logits,record),audit)
        del value
        print(json.dumps(dict(event='KNOCKOUT_SAMPLE_DONE',rank=rank,index=record['index'],
                              id=record['id'],completed_conditions=len(journal.rows),seconds=time.monotonic()-started)),flush=True)
    expected_rows=len(records[rank::config.WORLD])*len(conditions)
    if len(journal.rows)!=expected_rows or controls is None:raise ValueError('incomplete rank/control coverage')
    return dict(rows=len(journal.rows),reused=reused,new_forwards=calls,raw_sha256=common.file_sha(journal.path),
                controls_sha256=common.file_sha(controls_path),indices=[r['index'] for r in records[rank::config.WORLD]])


def main(argv=None):
    if 'torch' in sys.modules:raise RuntimeError('bind GPU before importing Torch')
    rank,device=device_binding(os.environ);os.environ['CUDA_VISIBLE_DEVICES']=device
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    a=arguments.parse(argv);folder=a.output_dir/'ranks'/f'rank{rank:02d}'
    report=dict(status='RUNNING',rank=rank,visible_device=device)
    try:
        import torch
        from samsone_stage1 import environment
        from . import runtime,admission
        expected=inputs.read(a.output_dir/'run_config.json')
        with storage.output_lock(folder):
            storage.claim_output(folder,dict(experiment_sha256=common.sha(expected),rank=rank))
            if torch.cuda.device_count()!=1:raise ValueError('exactly one visible GPU required')
            report['gpu_uuid']=str(torch.cuda.get_device_properties(0).uuid)
            manifest=inputs.verify(inputs.read(a.output_dir/'input_manifest.json'))
            inputs.verify_sources(manifest)
            env=environment.check()
            if env['status']!='ENVIRONMENT_READY':raise ValueError('worker environment failed')
            print(json.dumps(dict(event='KNOCKOUT_WORKER',stage='model_load_start',rank=rank)),flush=True)
            engine,model=runtime.construct(a,'cuda:0')
            print(json.dumps(dict(event='KNOCKOUT_WORKER',stage='model_load_done',rank=rank)),flush=True)
            actual=admission.identity(a,manifest,model,env)
            try:admission.verify_identity(expected,actual)
            except admission.IdentityMismatch as exc:
                report['identity_mismatches']=exc.differences
                common.write_json(folder/'identity_actual.json',actual);raise
            common.write_json(folder/'model_audit.json',model)
            report.update(run_samples(a,rank,engine,manifest,expected,folder))
            if runtime.state_digest(engine.instance.model)!=model['state_sha256']:
                raise ValueError('model state changed during experiment')
            inputs.verify_sources(manifest)
            if arguments.source_identity()!=expected['source_sha256']:raise ValueError('source changed during experiment')
            report.update(status='PASS',experiment_sha256=common.sha(expected),state_unchanged=True,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    except Exception as exc:report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    common.write_json(folder/'worker_report.json',report)
    print(json.dumps(report),flush=True)
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
