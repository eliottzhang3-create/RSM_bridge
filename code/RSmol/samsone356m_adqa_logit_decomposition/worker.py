"""One3090, no Torch before binding, complete-question artifact resume and strict final checks."""
import json
import os
import sys
import time
import traceback
from samsone_stage1 import common
from . import config,arguments,inputs,storage


def device_binding(env):
    if any(int(env.get(k,'1'))!=1 for k in ('WORLD_SIZE','LOCAL_WORLD_SIZE')) or any(int(env.get(k,'0'))!=0 for k in ('RANK','LOCAL_RANK')):
        raise ValueError('single local GPU worker required')
    devices=[x.strip() for x in env.get('CUDA_VISIBLE_DEVICES','0').split(',')]
    if len(devices)!=1 or not devices[0] or devices[0]=='-1':raise ValueError('exactly one scheduler-visible GPU required')
    return devices[0]


def run_samples(a,engine,manifest,binding,folder):
    from . import metrics
    rows=manifest['records'];journal=storage.Journal(folder,rows,common.sha(binding));reused=len(journal.rows);calls=0
    for record in rows[reused:]:
        started=time.monotonic();value=engine.prefix(a,record)
        z,audit=engine.extract(value,record,controls=record['row_index']<12);calls+=1
        exits={name:metrics.actual(z[t],record) for t,name in enumerate(config.EXITS)}
        journal.append(record,z,exits,audit);del value,z
        print(json.dumps(dict(event='LOGITS_QUESTION_DONE',row_index=record['row_index'],id=record['id'],
                              rows=len(journal.rows),exits=len(journal.rows)*3,seconds=time.monotonic()-started)),flush=True)
    if len(journal.rows)!=len(rows):raise ValueError('incomplete extraction')
    return dict(rows=len(journal.rows),exits=3*len(journal.rows),reused_questions=reused,new_questions=calls,new_audio_encodes=calls,
        new_formal_block_calls=70*calls,questions_sha256=common.file_sha(journal.path),progress_sha256=common.file_sha(journal.progress),
        artifact_inventory_sha256=common.sha([r['artifact'] for r in journal.rows]),
        scientific_status='READY' if all(r['audit']['scientific_status']=='READY' for r in journal.rows) else 'REVIEW_REQUIRED')


def main(argv=None):
    if 'torch' in sys.modules:raise RuntimeError('bind scheduler GPU before importing Torch')
    device=device_binding(os.environ);os.environ['CUDA_VISIBLE_DEVICES']=device
    a=arguments.parse(argv);folder=a.output_dir/'worker';report=dict(status='RUNNING',visible_device=device)
    try:
        import torch
        from samsone_stage1 import environment
        from . import runtime,admission
        torch.manual_seed(config.SEED);torch.cuda.manual_seed_all(config.SEED)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        binding=inputs.read(a.output_dir/'run_config.json')
        with storage.output_lock(folder):
            storage.claim_output(folder,dict(experiment_sha256=common.sha(binding),worker=0))
            if torch.cuda.device_count()!=1:raise ValueError('exactly one visible CUDA GPU required')
            report['gpu_uuid']=str(torch.cuda.get_device_properties(0).uuid)
            manifest=inputs.verify(inputs.read(a.output_dir/'input_manifest.json'));inputs.verify_sources(manifest)
            env=environment.check()
            if env['status']!='ENVIRONMENT_READY':raise ValueError('worker environment failed')
            engine,model=runtime.construct(a,'cuda:0')
            if inputs.describe(engine.instance,inputs.data.prepare(a)[0])!=manifest['records']:raise ValueError('worker native input/token alignment differs')
            actual=admission.identity(manifest,model,env)
            try:admission.verify_identity(binding,actual)
            except admission.IdentityMismatch as exc:
                report['identity_mismatches']=exc.differences;common.write_json(folder/'identity_actual.json',actual);raise
            common.write_json(folder/'model_audit.json',model)
            report.update(run_samples(a,engine,manifest,binding,folder));engine.verify()
            if runtime.state_digest(engine.instance.model)!=model['state_sha256']:raise ValueError('model state changed')
            inputs.verify_sources(manifest)
            if arguments.source_identity()!=binding['source_sha256']:raise ValueError('source changed during run')
            report.update(status='PASS',state_unchanged=True,experiment_sha256=common.sha(binding),
                          peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    except Exception as exc:report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    common.write_json(folder/'worker_report.json',report);print(json.dumps(report),flush=True)
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
