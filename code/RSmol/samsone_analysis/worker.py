"""Eight synchronized independent GPU workers; never import Torch before binding."""
import json
from pathlib import Path
import traceback
from .device import bind


def journal(path,identity,records,expected):
    from . import storage
    rows=storage.read_rows(path);seen=set()
    for r in rows:
        i=r['index']
        if (i not in expected or i in seen or r['run_sha256']!=identity['sha256']
                or r['record_sha256']!=storage.object_sha(records[i])):
            raise ValueError(f'journal identity/partition/duplicate differs: {path}')
        seen.add(i)
    progress=path.parent/'progress.json'
    if progress.exists():
        p=storage.read_json(progress)
        if p.get('phase')==path.stem and (type(p.get('completed')) is not int or p['completed']<0
                                         or p['completed']>len(rows) or p.get('total')!=len(expected)):
            raise ValueError('progress conflicts with durable question journal')
    return rows,seen


def run(a,binding):
    import datetime
    import torch
    import torch.distributed as dist
    from . import config,storage,inputs,runtime,results
    from .cache import Cache
    manifest=inputs.validate(storage.read_json(a.manifest));records=manifest['records']
    identity=storage.verify_seal(storage.read_json(a.output_dir/'run_config.json'))
    if identity['manifest_sha256']!=manifest['manifest_sha256']:raise ValueError('worker manifest identity differs')
    rt,audit=runtime.load(a)
    if audit['checkpoint_sha256']!=identity['checkpoint_sha256']:raise ValueError('checkpoint changed after coordinator freeze')
    rank=binding['rank'];root=a.output_dir/'ranks'/f'rank{rank:02d}';root.mkdir(parents=True,exist_ok=True)
    device=torch.cuda.get_device_properties(0)
    if '3090' not in device.name:raise ValueError(f'expected assigned 3090, got {device.name}')
    dist.init_process_group('gloo',timeout=datetime.timedelta(minutes=60))
    def gather(value):
        all_values=[None]*8;dist.all_gather_object(all_values,value);return all_values
    signatures=gather(dict(checkpoint=audit['checkpoint_sha256'],parameters=audit['destination_dtype'],
                           layers=audit['physical_layers'],width=rt.lm.config.hidden_size,vocab=rt.lm.config.vocab_size,
                           torch=torch.__version__,device=device.name,uuid=str(getattr(device,'uuid',binding['worker_cuda_visible_devices']))))
    if any({k:v for k,v in s.items() if k!='uuid'}!={k:v for k,v in signatures[0].items() if k!='uuid'} for s in signatures):
        raise ValueError('eight workers disagree on model/precision/environment')
    if len({s['uuid'] for s in signatures})!=8:raise ValueError('workers are not on eight distinct GPUs')
    storage.write_json(root/'model_report.json',dict(binding=binding,gpu_signatures=signatures,model=audit))
    cache=Cache(a.output_dir,identity,rt)
    def cohort(indices):
        from mizar_layer_pair_search.audio import prepare_selected_rows,clear_selected_rows
        clear_selected_rows();prepare_selected_rows([records[i] for i in indices])
    def row(i,**values):return dict(index=i,key=records[i]['key'],run_sha256=identity['sha256'],record_sha256=storage.object_sha(records[i]),**values)
    def progress(phase,count,total):
        storage.write_json(root/'progress.json',dict(phase=phase,completed=count,total=total))
    def sync(phase,count,total):
        all_progress=gather(dict(rank=rank,phase=phase,completed=count,total=total))
        if any(p['phase']!=phase or p['completed']!=p['total'] for p in all_progress):raise ValueError('rank phase coverage differs')
        if rank==0:print(json.dumps(dict(status='PHASE_COMPLETE',phase=phase,ranks=all_progress)),flush=True)
    def control(value,**kwargs):
        report=rt.controls(value,**kwargs)
        label='tracing' if kwargs.get('tracing') else config.condition_name(kwargs.get('drop',()))
        storage.write_json(root/f'controls_{label}.json',report)
    own=list(range(rank,len(records),8));cohort(own)
    if a.method=='cka':
        control(cache.prefix(records[own[0]]))
        path=root/'cka.jsonl';saved,done=journal(path,identity,records,set(own))
        for i in own:
            if i in done:continue
            logits,features=rt.forward(cache.prefix(records[i]),capture='pooled')
            storage.tensor_write(a.output_dir/'features'/f'{i:05d}.pt',features,
                                 dict(index=i,row_sha256=storage.object_sha(records[i]),run_sha256=identity['sha256']))
            storage.append(path,row(i,decision=runtime.decision(records[i],logits)))
            done.add(i);progress('cka',len(done),len(own))
        sync('cka',len(done),len(own))
    elif a.method in ('ablation','triplet'):
        for drop in config.conditions(a.method):
            name=config.condition_name(drop);control(cache.prefix(records[own[0]]),drop=drop)
            path=root/f'{name}.jsonl';saved,done=journal(path,identity,records,set(own))
            for i in own:
                if i in done:continue
                logits,_=rt.forward(cache.prefix(records[i]),drop=drop)
                storage.append(path,row(i,condition=name,dropped_layers=list(drop),decision=runtime.decision(records[i],logits)))
                done.add(i);progress(name,len(done),len(own))
            sync(name,len(done),len(own))
    else:
        own=manifest['shuffle_order'][rank::8];cohort(own)
        control(cache.prefix(records[own[0]]),tracing=True)
        path=root/'screening.jsonl';saved,done=journal(path,identity,records,set(own))
        for i in own:
            if i in done:continue
            value=cache.prefix(records[i]);clean,states=rt.forward(value,capture='text')
            silent,_=rt.forward(rt.silence(value))
            clean=runtime.decision(records[i],clean);silent=runtime.decision(records[i],silent)
            qualify,why=results.eligible(records[i],clean,silent)
            if qualify:cache.put(records[i],'text',states)
            storage.append(path,row(i,clean=clean,silent=silent,eligible=qualify,reason=why))
            done.add(i);progress('screening',len(done),len(own))
        sync('screening',len(done),len(own))
        parts=[]
        for r in range(8):parts.append(storage.read_rows(a.output_dir/'ranks'/f'rank{r:02d}'/'screening.jsonl'))
        screen=results.merge(parts,range(len(records)))
        for item in screen:
            if (item['eligible'],item['reason'])!=results.eligible(records[item['index']],item['clean'],item['silent']):raise ValueError('saved screening decision inconsistent')
        selection=results.select(manifest,screen)
        if rank==0:
            storage.write_json(a.output_dir/'selection.json',selection)
            storage.write_jsonl(a.output_dir/'screening.jsonl',screen)
        dist.barrier()
        if a.stage=='select' or selection['status']!='SELECTED':
            sync('selection_only',0,0)
        else:
            selected=selection['selected_indices'];mine=selected[rank::8]
            # Shared CPU caches are partitioned once; no 30-fold disk reload of raw states.
            values={i:cache.prefix(records[i]) for i in mine}
            states={i:cache.text(records[i]) for i in mine}
            probe=mine[0] if mine else selected[0]
            control(cache.prefix(records[probe]),tracing=True)
            plogits,pstates=rt.forward(cache.prefix(records[probe]),capture='text')
            if not torch.equal(pstates,cache.text(records[probe])):raise ValueError('saved clean state differs from fresh recapture')
            lookup={r['index']:r for r in screen}
            clean_logits={}
            for i in mine:
                cl,_=rt.forward(values[i]);sl,_=rt.forward(rt.silence(values[i]))
                clean_logits[i]=cl
                runtime.same_decision(runtime.decision(records[i],cl),lookup[i]['clean'])
                runtime.same_decision(runtime.decision(records[i],sl),lookup[i]['silent'])
            for layer in range(1,31):
                path=root/f'patch_{layer:02d}.jsonl';saved,done=journal(path,identity,records,set(mine))
                for i in mine:
                    if i in done:continue
                    logits,_=rt.forward(rt.silence(values[i]),patch_layer=layer,patch=states[i][layer-1].unsqueeze(0))
                    d=runtime.decision(records[i],logits)
                    if layer==30:
                        if not torch.equal(logits,clean_logits[i]):raise ValueError('layer30 patched full-vocabulary raw logits differ from clean')
                        runtime.same_decision(d,lookup[i]['clean'])
                    storage.append(path,row(i,layer=layer,decision=d,selection_sha256=selection['sha256']))
                    done.add(i);progress(f'patch_{layer:02d}',len(done),len(mine))
                sync(f'patch_{layer:02d}',len(done),len(mine))
    storage.write_json(root/'done.json',dict(status='PASS',run_sha256=identity['sha256']))
    dist.destroy_process_group()


def main(argv=None):
    binding=bind()
    from . import arguments,storage
    a=arguments.parse(argv)
    try:run(a,binding)
    except Exception as exc:
        storage.write_json(a.output_dir/'ranks'/f'rank{binding["rank"]:02d}'/'error.json',
                           dict(status='FAILED',error=repr(exc),traceback=traceback.format_exc()))
        raise
    return 0


if __name__=='__main__':raise SystemExit(main())
