"""One complete clean prefix forward per question, partitioned over four 5090s."""
from pathlib import Path
import json
import traceback
from eureka_analysis.device import bind
from . import config, storage


def feature_path(directory, index): return Path(directory)/'boundaries'/f'{index:05d}.pt'


def expected(identity, record):
    return dict(run_sha256=identity['sha256'], record_sha256=storage.object_sha(record),
                capture='last_token_h0_through_h28_before_final_norm', dtype='bfloat16')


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
    from eureka_analysis import audio as native_inputs
    from .metrics import distances, validate_decision
    from eureka_analysis.runtime import decision
    from eureka_analysis.runtime import write_controls
    path=root/'samples.jsonl';saved,done=journal(path,identity,records,set(own))
    probe=records[own[0]] if own else records[0]
    with native_inputs.prepared([records[i] for i in own] or [probe]):
        # Additional read-only checks only on each rank's first question.
        write_controls(rt,rt.prefix(probe,reference=True),root/'controls.json')
        for i in own:
            if i in done: continue
            value=rt.prefix(records[i]);logits,states=rt.boundaries(value)
            d=decision(records[i],logits);validate_decision(records[i],d)
            metrics=distances(states.float().numpy())
            storage.tensor_write(feature_path(a.output_dir,i),states,expected(identity,records[i]))
            row=dict(index=i,key=records[i]['key'],run_sha256=identity['sha256'],record_sha256=storage.object_sha(records[i]),
                     prefix_length=value['prefix'].shape[1],text_length=len(value['text_positions']),audio_positions=value['audio_positions'].tolist(),text_positions=value['text_positions'].tolist(),input_detail=value['detail'],decision=d,
                     **{k:metrics[k].tolist() for k in ('adjacent','norms','relative_update')})
            storage.append(path,row);done.add(i)
            storage.write_json(root/'progress.json',dict(run_sha256=identity['sha256'],completed=len(done),total=len(own)))
            print(json.dumps(dict(event='ANGULAR_SAMPLE_DONE',rank=root.name,index=i,key=records[i]['key'],
                 completed=len(done),total=len(own),correct=d['correct'],mean_adjacent=float(metrics['adjacent'].mean()))),flush=True)
    return dict(completed=len(done),total=len(own))

def run(a,binding):
    import torch.distributed as dist
    from eureka_analysis import inputs,runtime,distributed
    manifest=inputs.validate(storage.read_json(a.manifest));records=manifest['records']
    identity=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
    if identity['manifest_sha256']!=manifest['manifest_sha256']: raise ValueError('worker manifest differs')
    rank=binding['rank'];root=a.output_dir/'ranks'/f'rank{rank:02d}';root.mkdir(parents=True,exist_ok=True)
    rt,audit=runtime.load(a)
    distributed.initialize(binding,audit,identity,root)
    try:
        progress=process(a,rt,identity,records,list(range(rank,len(records),config.WORLD)),root)
        distributed.finish(root,identity,dict(rank=rank,**progress))
    finally: dist.destroy_process_group()

def main(argv=None):
    binding=bind()
    from eureka_analysis.arguments import parse
    a=parse(argv)
    try: run(a,binding)
    except Exception as exc:
        storage.write_json(a.output_dir/'ranks'/f'rank{binding["rank"]:02d}'/'error.json',
            dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc(),
                 controls=getattr(exc,'report',None)))
        raise
    return 0
if __name__=='__main__': raise SystemExit(main())


