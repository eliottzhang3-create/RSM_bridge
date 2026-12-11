"""Single3090 worker; matched baselines for995, all selected arms, atomic question resume."""
import json
import os
import sys
import time
import traceback
from samsone_stage1 import common
from samsone356m_adqa_logit_decomposition.worker import device_binding
from . import config,arguments,inputs,storage,selection


def run_samples(a,engine,manifest,binding,folder):
    import numpy as np
    from . import metrics
    records=manifest['records'];journal=storage.Journal(folder,records,common.sha(binding));reused=len(journal.rows)
    new=0;selected_new=0
    for record in records[reused:]:
        start=time.monotonic();nv,sv,frontend=engine.prefix_pair(a,record)
        normal=engine.clean(nv,record,controls=record['row_index']<12);silent=engine.clean(sv,record,controls=record['row_index']<12)
        arrays=[*normal['logits'],*silent['logits']]
        exits={name:metrics.actual(z,record) for name,z in zip(config.BASE_NAMES,arrays)}
        audits=dict(normal=normal['audit'],silent=silent['audit']);yes=selection.eligible(exits)
        if yes:
            for c in config.conditions():
                z,audit=engine.restore(normal,silent,record,c,controls=journal.selected<12)
                for i,e in enumerate(c['exits']):exits[c['id']+'_'+e]=metrics.actual(z[i],record);arrays.append(z[i])
                audits[c['id']]=audit
            selected_new+=1
        journal.append(record,np.stack(arrays),exits,frontend,audits);new+=1
        del nv,sv,normal,silent,arrays
        print(json.dumps(dict(event='AUDIO_RESTORE_QUESTION_DONE',row_index=record['row_index'],id=record['id'],eligible=yes,
            screened=len(journal.rows),selected=journal.selected,seconds=time.monotonic()-start)),flush=True)
    if len(journal.rows)!=len(records):raise ValueError('incomplete screening')
    cohort=selection.cohort(records,journal.rows,common.sha(binding));path=folder/'selection.json'
    if path.exists() and inputs.read(path)!=cohort:raise ValueError('existing selection differs from complete baselines')
    common.write_json(path,cohort)
    return dict(rows=len(journal.rows),selected=journal.selected,exits=6*len(journal.rows)+7*journal.selected,
        reused_questions=reused,new_questions=new,new_selected=selected_new,new_audio_encodes=2*new,
        new_normal_audio_encodes=new,new_silent_audio_encodes=new,new_formal_block_calls=140*new+121*selected_new,
        questions_sha256=common.file_sha(journal.path),progress_sha256=common.file_sha(journal.progress),selection_sha256=cohort['sha256'],
        selection_status=cohort['status'],artifact_inventory_sha256=common.sha([r['artifact'] for r in journal.rows]),
        scientific_status='READY' if all(a['scientific_status']=='READY' for r in journal.rows for a in r['audits'].values()) else 'REVIEW_REQUIRED')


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
            if inputs.ensure(a)!=manifest:raise ValueError('worker MMAR inputs differ')
            engine,model=runtime.construct(a,'cuda:0');inputs.describe(engine.instance,manifest['records'])
            actual=admission.identity(manifest,model,env)
            try:admission.verify_identity(binding,actual)
            except admission.IdentityMismatch as exc:
                report['identity_mismatches']=exc.differences;common.write_json(folder/'identity_actual.json',actual);raise
            common.write_json(folder/'model_audit.json',model)
            report.update(run_samples(a,engine,manifest,binding,folder));engine.verify()
            if runtime.state_digest(engine.instance.model)!=model['state_sha256']:raise ValueError('model state changed')
            inputs.verify_sources(manifest)
            if arguments.source_identity()!=binding['source_sha256']:raise ValueError('source changed during run')
            report.update(status='PASS',state_unchanged=True,experiment_sha256=common.sha(binding),peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(0))
    except Exception as exc:report.update(status='FAILED',error=repr(exc),traceback=traceback.format_exc())
    common.write_json(folder/'worker_report.json',report);print(json.dumps(report),flush=True)
    return int(report['status']!='PASS')


if __name__=='__main__':raise SystemExit(main())
