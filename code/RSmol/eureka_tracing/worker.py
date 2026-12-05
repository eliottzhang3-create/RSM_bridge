"""Screen complete cohorts, then patch one selected question at a time."""
import json
from pathlib import Path
import traceback
from eureka_analysis import config,storage
from eureka_analysis.device import bind

def journal(path,identity,records,expected):
    rows=storage.read_rows(path);seen=set()
    for row in rows:
        i=row['index']
        if (i not in expected or i in seen or row['key']!=records[i]['key']
                or row['run_sha256']!=identity['sha256'] or row['record_sha256']!=storage.object_sha(records[i])):
            raise ValueError(f'journal identity/partition/duplicate differs: {path}')
        seen.add(i)
    progress=path.parent/'progress.json'
    if progress.exists():
        p=storage.read_json(progress)
        if p.get('phase')==path.stem and (p.get('run_sha256')!=identity['sha256']
                or type(p.get('completed')) is not int or not 0<=p['completed']<=len(rows) or p.get('total')!=len(expected)):
            raise ValueError('progress conflicts with durable tracing journal')
    return rows,seen

def cache_path(directory,index): return Path(directory)/'cache'/f'{index:05d}.pt'

def cache_meta(identity,record):
    return dict(run_sha256=identity['sha256'],record_sha256=storage.object_sha(record),capture='raw_postblock_all_non_audio_positions')

def selected_cache(a,rt,identity,record,screen):
    import torch
    from eureka_analysis.runtime import decision,same_decision
    path=cache_path(a.output_dir,record['index']);meta=cache_meta(identity,record)
    if path.exists() or path.with_suffix('.json').exists():
        if not path.exists() or not path.with_suffix('.json').exists():
            # A tensor written before its metadata was never journalled: recapture it.
            value=None
        else: value,_=storage.tensor_read(path,meta)
    else: value=None
    if value is None:
        clean=rt.prefix(record);silent=rt.silence(clean)
        cl,states=rt.forward(clean,capture='text');sl,_=rt.forward(silent)
        value=dict(clean=clean,silent=silent,states=states,clean_logits=cl,silent_logits=sl)
        storage.tensor_write(path,value,meta)
    clean,silent,states=value['clean'],value['silent'],value['states']
    seq=clean['prefix'].shape[1];text=clean['text_positions'];audio=clean['audio_positions']
    if (states.shape!=(config.LAYERS,len(text),config.HIDDEN) or states.dtype!=torch.bfloat16
            or clean['prefix'].shape!=(1,seq,config.HIDDEN) or silent['prefix'].shape!=clean['prefix'].shape
            or sorted(text.tolist()+audio.tolist())!=list(range(seq))
            or not torch.equal(clean['input_ids'],silent['input_ids'])
            or not torch.equal(clean['prefix'][:,text],silent['prefix'][:,text])
            or any(not bool(torch.isfinite(t).all()) for t in (states,clean['prefix'],silent['prefix']))):
        raise ValueError('invalid selected raw state/prefix cache')
    same_decision(decision(record,value['clean_logits']),screen['clean'])
    same_decision(decision(record,value['silent_logits']),screen['silent'])
    return value

def screening(a,rt,identity,manifest,rank,root):
    from eureka_analysis import audio
    from eureka_analysis.runtime import decision
    from eureka_analysis.runtime import write_controls
    from eureka_angular.metrics import validate_decision
    from . import results
    records=manifest['records'];own=manifest['shuffle_order'][rank::config.WORLD]
    path=root/'screening.jsonl';saved,done=journal(path,identity,records,set(own))
    for row in saved:
        validate_decision(records[row['index']],row['clean']);validate_decision(records[row['index']],row['silent'])
        if (row['eligible'],row['reason'])!=results.eligible(records[row['index']],row['clean'],row['silent']):
            raise ValueError('saved screening qualification differs')
    probe=records[own[0]] if own else records[0]
    with audio.prepared([records[i] for i in own] or [probe]):
        write_controls(rt,rt.prefix(probe,reference=True),root/'controls_screening.json',tracing=True)
        for i in own:
            if i in done: continue
            record=records[i];value=rt.prefix(record)
            cl,_=rt.forward(value);sl,_=rt.forward(rt.silence(value))
            clean,silent=decision(record,cl),decision(record,sl)
            eligible,why=results.eligible(record,clean,silent)
            storage.append(path,dict(index=i,key=record['key'],run_sha256=identity['sha256'],
                record_sha256=storage.object_sha(record),clean=clean,silent=silent,eligible=eligible,reason=why,
                input_detail=value['detail'],audio_positions=value['audio_positions'].tolist(),
                text_positions=value['text_positions'].tolist()))
            done.add(i)
            storage.write_json(root/'progress.json',dict(run_sha256=identity['sha256'],phase='screening',completed=len(done),total=len(own)))
            print(json.dumps(dict(event='SCREENING_SAMPLE_DONE',rank=rank,index=i,eligible=eligible,completed=len(done),total=len(own))),flush=True)
    return dict(completed=len(done),total=len(own))

def patches(a,rt,identity,manifest,selection,screen,rank,root):
    import torch
    from eureka_analysis import audio
    from eureka_analysis.runtime import decision,same_decision
    from eureka_analysis.runtime import write_controls
    from eureka_angular.metrics import validate_decision
    records=manifest['records'];mine=selection['selected_indices'][rank::config.WORLD]
    lookup={r['index']:r for r in screen};done={}
    for layer in range(1,config.LAYERS+1):
        rows,done[layer]=journal(root/f'patch_{layer:02d}.jsonl',identity,records,set(mine))
        for row in rows:
            if row['layer']!=layer or row['selection_sha256']!=selection['sha256']: raise ValueError('patch layer/selection differs')
            validate_decision(records[row['index']],row['decision'])
    probe=records[mine[0]] if mine else records[selection['selected_indices'][0]]
    with audio.prepared([records[i] for i in mine] or [probe]):
        write_controls(rt,rt.prefix(probe,reference=True),root/'controls_patch.json',tracing=True)
        for i in mine:
            record=records[i];value=selected_cache(a,rt,identity,record,lookup[i])
            # Recapture one selected cache per rank to verify durable state replay.
            if i==mine[0]:
                fresh,states=rt.forward(value['clean'],capture='text')
                if not torch.equal(fresh,value['clean_logits']) or not torch.equal(states,value['states']):
                    raise ValueError('selected cache differs from fresh raw-state replay')
            for layer in range(1,config.LAYERS+1):
                if i in done[layer]: continue
                logits,_=rt.forward(value['silent'],patch_layer=layer,patch=value['states'][layer-1].unsqueeze(0))
                d=decision(record,logits)
                if layer==config.LAYERS:
                    if not torch.equal(logits,value['clean_logits']): raise ValueError('final layer full raw logits differ from clean')
                    same_decision(d,lookup[i]['clean'])
                storage.append(root/f'patch_{layer:02d}.jsonl',dict(index=i,key=record['key'],
                    run_sha256=identity['sha256'],record_sha256=storage.object_sha(record),
                    selection_sha256=selection['sha256'],layer=layer,decision=d))
                done[layer].add(i)
                storage.write_json(root/'progress.json',dict(run_sha256=identity['sha256'],phase=f'patch_{layer:02d}',completed=len(done[layer]),total=len(mine)))
            print(json.dumps(dict(event='TRACING_SAMPLE_DONE',rank=rank,index=i,layers=config.LAYERS)),flush=True)
            del value
    return dict(completed=sum(len(v) for v in done.values()),total=len(mine)*config.LAYERS)

def run(a,binding):
    import torch.distributed as dist
    from eureka_analysis import inputs,runtime,distributed
    from . import results
    manifest=inputs.validate(storage.read_json(a.manifest));records=manifest['records']
    identity=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
    if identity['manifest_sha256']!=manifest['manifest_sha256']: raise ValueError('worker manifest identity differs')
    rank=binding['rank'];root=a.output_dir/'ranks'/f'rank{rank:02d}';root.mkdir(parents=True,exist_ok=True)
    rt,audit=runtime.load(a)
    distributed.initialize(binding,audit,identity,root)
    try:
        progress=screening(a,rt,identity,manifest,rank,root)
        if any(p['completed']!=p['total'] for p in distributed.gather(progress)): raise ValueError('incomplete screening')
        parts=[]
        for r in range(config.WORLD):
            rows,_=journal(a.output_dir/'ranks'/f'rank{r:02d}'/'screening.jsonl',identity,records,set(manifest['shuffle_order'][r::config.WORLD]))
            parts.append(rows)
        screen=results.merge(parts,range(len(records)));selection=results.select(manifest,screen)
        if rank==0:
            storage.write_json(a.output_dir/'selection.json',selection)
            storage.write_jsonl(a.output_dir/'screening.jsonl',screen)
        dist.barrier()
        if a.stage=='all' and selection['status']=='SELECTED':
            progress=patches(a,rt,identity,manifest,selection,screen,rank,root)
        distributed.finish(root,identity,progress)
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
