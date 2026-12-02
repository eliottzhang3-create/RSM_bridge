"""One complete clean prefix forward per question, partitioned over four 3090s."""
from pathlib import Path
import json
import traceback
from samsone356m_angular.device import bind
from . import config, storage


def feature_path(directory, index): return Path(directory)/'boundaries'/f'{index:05d}.pt'


def expected(identity, record):
    return dict(run_sha256=identity['sha256'], record_sha256=storage.object_sha(record),
                capture='last_token_h0_through_h32_before_final_norm', dtype='bfloat16')


def read_feature(directory, identity, record):
    import torch
    states,_=storage.tensor_read(feature_path(directory,record['index']),expected(identity,record))
    if states.shape != (config.BOUNDARIES,config.HIDDEN) or states.dtype != torch.bfloat16 or not bool(torch.isfinite(states).all()):
        raise ValueError('invalid boundary cache shape/dtype/values')
    return states


def journal(path, identity, records, own):
    import numpy as np
    from .metrics import distances, validate_decision
    rows=storage.read_rows(path);seen=set()
    for row in rows:
        i=row['index']
        if (i not in own or i in seen or row['run_sha256']!=identity['sha256'] or row['key']!=records[i]['key']
                or row['record_sha256']!=storage.object_sha(records[i])):
            raise ValueError(f'journal identity/partition/duplicate mismatch: {path}')
        states=read_feature(path.parents[2],identity,records[i])
        value=distances(states.float().numpy())
        for key in ('adjacent','norms','relative_update'):
            if not np.allclose(row[key],value[key],rtol=2e-13,atol=2e-13):
                raise ValueError(f'journal metric differs from saved boundary state: {key}')
        validate_decision(records[i],row['decision']);seen.add(i)
    progress=path.parent/'progress.json'
    if progress.exists():
        p=storage.read_json(progress)
        if (p.get('run_sha256')!=identity['sha256'] or type(p.get('completed')) is not int
                or not 0<=p['completed']<=len(rows) or p.get('total')!=len(own)):
            raise ValueError('progress conflicts with durable angular journal')
    return rows,seen


def process(a, rt, identity, records, own, root):
    """Separately testable production extraction/resume loop; no CUDA fixture here."""
    from . import native_inputs
    from .metrics import distances, validate_decision
    from .runtime import decision
    path=root/'samples.jsonl';saved,done=journal(path,identity,records,set(own))
    probe=records[own[0]] if own else records[0]
    with native_inputs.prepared([records[i] for i in own] or [probe]):
        # Additional read-only checks only on each rank's first question.
        storage.write_json(root/'controls.json',rt.controls_boundaries(rt.prefix(probe)))
        for i in own:
            if i in done: continue
            value=rt.prefix(records[i]);logits,states=rt.boundaries(value)
            d=decision(records[i],logits);validate_decision(records[i],d)
            metrics=distances(states.float().numpy())
            storage.tensor_write(feature_path(a.output_dir,i),states,expected(identity,records[i]))
            row=dict(index=i,key=records[i]['key'],run_sha256=identity['sha256'],record_sha256=storage.object_sha(records[i]),
                     prefix_length=value['prefix'].shape[1],text_length=len(records[i]['prompt_ids']),decision=d,
                     **{k:metrics[k].tolist() for k in ('adjacent','norms','relative_update')})
            storage.append(path,row);done.add(i)
            storage.write_json(root/'progress.json',dict(run_sha256=identity['sha256'],completed=len(done),total=len(own)))
            print(json.dumps(dict(event='ANGULAR_SAMPLE_DONE',rank=root.name,index=i,key=records[i]['key'],
                 completed=len(done),total=len(own),correct=d['correct'],mean_adjacent=float(metrics['adjacent'].mean()))),flush=True)
    return dict(completed=len(done),total=len(own))


def run(a, binding):
    import datetime
    import torch
    import torch.distributed as dist
    from . import inputs, runtime
    manifest=inputs.validate(storage.read_json(a.manifest));records=manifest['records']
    identity=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
    if identity['manifest_sha256']!=manifest['manifest_sha256']:raise ValueError('worker manifest identity differs')
    device=torch.cuda.get_device_properties(0)
    if '3090' not in device.name:raise ValueError(f'expected allocated 3090, got {device.name}')
    rt,audit=runtime.load(a)
    if audit['checkpoint_sha256']!=identity['checkpoint_sha256']:raise ValueError('checkpoint changed after freeze')
    rank=binding['rank'];root=a.output_dir/'ranks'/f'rank{rank:02d}';root.mkdir(parents=True,exist_ok=True)
    dist.init_process_group('gloo',timeout=datetime.timedelta(minutes=60))
    try:
        signature=dict(checkpoint=audit['checkpoint_sha256'],dtype=audit['destination_dtype'],
                       layers=audit['physical_layers'],width=rt.lm.config.hidden_size,vocab=rt.lm.config.vocab_size,
                       torch=torch.__version__,name=device.name,uuid=str(getattr(device,'uuid',binding['worker_cuda_visible_devices'])))
        signatures=[None]*config.WORLD;dist.all_gather_object(signatures,signature)
        if (len({s['uuid'] for s in signatures})!=config.WORLD or
                any({k:v for k,v in s.items() if k!='uuid'}!={k:v for k,v in signatures[0].items() if k!='uuid'} for s in signatures)):
            raise ValueError('four workers disagree or share a GPU')
        storage.write_json(root/'model_report.json',dict(binding=binding,model=audit,gpu_signatures=signatures))
        progress=process(a,rt,identity,records,list(range(rank,len(records),config.WORLD)),root)
        all_progress=[None]*config.WORLD;dist.all_gather_object(all_progress,dict(rank=rank,**progress))
        if any(p['completed']!=p['total'] for p in all_progress):raise ValueError('incomplete rank coverage')
        storage.write_json(root/'done.json',dict(status='PASS',run_sha256=identity['sha256'],**progress))
        if rank==0:print(json.dumps(dict(event='ANGULAR_EXTRACTION_COMPLETE',ranks=all_progress)),flush=True)
    finally:dist.destroy_process_group()


def main(argv=None):
    binding=bind()  # Before any Torch import.
    from .arguments import parse
    a=parse(argv)
    try:run(a,binding)
    except Exception as exc:
        storage.write_json(a.output_dir/'ranks'/f'rank{binding["rank"]:02d}'/'error.json',
                           dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':raise SystemExit(main())
