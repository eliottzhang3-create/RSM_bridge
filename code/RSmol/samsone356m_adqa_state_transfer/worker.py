"""Bind one of four allocated GPUs before Torch import; all 108 conditions per selected question."""
import json
import os
import sys
import time
import traceback
from samsone_stage1 import common
from . import config,arguments,inputs,storage,metrics


def device_binding(env):
    rank,local,world,lworld=(int(env[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE'))
    devices=[v.strip() for v in env.get('CUDA_VISIBLE_DEVICES',','.join(map(str,range(config.WORLD)))).split(',')]
    if (world!=config.WORLD or lworld!=config.WORLD or rank!=local or not 0<=rank<config.WORLD or len(devices)!=config.WORLD
            or len(set(devices))!=config.WORLD or any(not v or v=='-1' for v in devices)):
        raise ValueError('four distinct scheduler-visible GPUs with four local workers required')
    return rank,devices[rank]


def run_samples(a,rank,engines,manifest,binding,folder):
    from .runtime import controls
    records=manifest['records'];journal=storage.Journal(folder,records,rank)
    reused=len(journal.rows);clean_calls=patch_calls=prefix_calls=0
    path=folder/'controls.json';saved=inputs.read(path) if path.exists() else None
    if saved is not None and (saved.get('status')!='PASS' or saved.get('experiment_sha256')!=common.sha(binding)):
        raise ValueError('saved control status/identity differs')
    for record in records[rank::config.WORLD]:
        prior=journal.samples.get(record['row_index'])
        if prior and (not prior['baseline']['selected'] or len(prior['patches'])==108):continue
        start=time.monotonic();print(json.dumps(dict(event='TRANSFER_BEGIN',rank=rank,id=record['id'],index=record['row_index'])),flush=True)
        values={m:engines[m].prefix(a,record) for m in ('full','loop')};prefix_calls+=2
        clean={m:engines[m].clean(values[m]) for m in ('full','loop')};clean_calls+=2
        decisions={m:metrics.decision(clean[m]['logits'],record) for m in ('full','loop')}
        if saved is None:
            saved=dict(controls(engines['full'],engines['loop'],values['full'],values['loop'],clean['full'],clean['loop'],record),
                       experiment_sha256=common.sha(binding),row_index=record['row_index'])
            common.write_json(path,saved)
        if prior is None:
            journal.append(record,'baseline',**decisions,selected=decisions['full']['correct'])
            prior=journal.samples[record['row_index']]
        elif any(prior['baseline'][m]!=decisions[m] for m in ('full','loop')):
            raise ValueError('recomputed clean baseline differs from frozen selection/readout; refusing mixed resume')
        if prior['baseline']['selected']:
            for condition in config.conditions()[len(prior['patches']):]:
                z,audit=engines['full'].transplant(clean['full'],clean['loop'],record,condition);patch_calls+=1
                journal.append(record,condition['id'],decision=metrics.decision(z,record),patch_audit=audit)
        del clean,values
        print(json.dumps(dict(event='TRANSFER_DONE',rank=rank,id=record['id'],selected=prior['baseline']['selected'],
                              completed_records=len(journal.rows),seconds=time.monotonic()-start)),flush=True)
    if not journal.complete() or saved is None:raise ValueError('rank coverage/controls incomplete')
    selected=sum(s['baseline']['selected'] for s in journal.samples.values())
    return dict(rows=len(journal.rows),questions=len(journal.samples),selected=selected,patches=108*selected,reused_records=reused,
        new_clean_forwards=clean_calls,new_patch_forwards=patch_calls,new_audio_encodes=prefix_calls,
        raw_sha256=common.file_sha(journal.path),controls_sha256=common.file_sha(path),
        indices=[r['row_index'] for r in records[rank::config.WORLD]],scientific_status=saved['scientific_status'])


def main(argv=None):
    if 'torch' in sys.modules:raise RuntimeError('GPU must be bound before Torch import')
    rank,device=device_binding(os.environ);os.environ['CUDA_VISIBLE_DEVICES']=device
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    a=arguments.parse(argv);folder=a.output_dir/'ranks'/f'rank{rank:02d}';report=dict(status='RUNNING',rank=rank,visible_device=device)
    try:
        import torch
        from samsone_stage1 import environment
        from . import runtime,admission
        torch.manual_seed(config.SEED);torch.cuda.manual_seed_all(config.SEED)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        expected=inputs.read(a.output_dir/'run_config.json')
        with storage.output_lock(folder):
            storage.claim_output(folder,dict(experiment_sha256=common.sha(expected),rank=rank))
            if torch.cuda.device_count()!=1:raise ValueError('worker must see exactly one GPU')
            report['gpu_uuid']=str(torch.cuda.get_device_properties(0).uuid)
            manifest=inputs.verify(inputs.read(a.output_dir/'input_manifest.json'));inputs.verify_sources(manifest)
            env=environment.check()
            if env['status']!='ENVIRONMENT_READY':raise ValueError('worker environment failed')
            engines={};models={}
            for m in ('full','loop'):
                print(json.dumps(dict(event='TRANSFER_MODEL_LOAD',rank=rank,model=m)),flush=True)
                engines[m],models[m]=runtime.construct(a,m,'cuda:0')
                if inputs.describe(engines[m].instance,inputs.data.prepare(a)[0])!=manifest['records']:
                    raise ValueError('worker token alignment differs')
            actual=admission.identity(manifest,models,env)
            try:admission.verify_identity(expected,actual)
            except admission.IdentityMismatch as exc:
                report['identity_mismatches']=exc.differences;common.write_json(folder/'identity_actual.json',actual);raise
            common.write_json(folder/'model_audits.json',models)
            report.update(run_samples(a,rank,engines,manifest,expected,folder))
            for m in engines:
                engines[m].verify()
                if runtime.state_digest(engines[m].instance.model)!=models[m]['state_sha256']:raise ValueError('model state changed: '+m)
            inputs.verify_sources(manifest)
            if arguments.source_identity()!=expected['source_sha256']:raise ValueError('source changed during execution')
            report.update(status='PASS',experiment_sha256=common.sha(expected),state_unchanged=True,
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    except Exception as exc:report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    common.write_json(folder/'worker_report.json',report);print(json.dumps(report),flush=True)
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
