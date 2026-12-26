"""Own214 preparation, model-only reset and two formal FP32 epochs; exact resume."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
import json
import gc
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from . import checkpoint
from .contract import (EPOCHS, RECIPE, WORLD_SIZE, SEED, code_identity, cursor, digest, geometry,
                       identity, load_sealed, lr_at, lrs_at, write_json)
from .data import AudioDataset, Records, collate, verify_index, verify_dataset
from .model import build, frozen_digest, gradient_audit, source_probe
from .contract import text_epoch,stage_lrs_at
from .preflight import build_optimizer, environment_identity
from .staging import Stager


def collective(label, function):
    result, error = None, None
    try:
        result = function()
    except Exception:
        error = traceback.format_exc()
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"{label} failed collectively: {errors}")
    return result


def update_indices(order, update, rank, g):
    chunk = order[update * g["global_batch_size"]:(update + 1) * g["global_batch_size"]]
    local = chunk[rank::g["world_size"]]
    count = (len(chunk) + g["world_size"] * g["microbatch"] - 1) // (g["world_size"] * g["microbatch"])
    return [local[i*g["microbatch"]:(i+1)*g["microbatch"]] for i in range(count)]


def move(batch, device):
    return {key: {k: v.to(device) for k, v in value.items()} if isinstance(value, dict)
            else value.to(device) for key, value in batch.items()}


from .optimization import optimizer_update, set_lrs


def epoch_order(rows, epoch):
    return torch.randperm(rows, generator=torch.Generator().manual_seed(SEED + text_epoch(epoch) - 1)).tolist()


def reset_for_formal(model,optimizer,g,device):
    """Retain all model tensors/objects, discard ALL training state."""
    optimizer.zero_grad(set_to_none=True)
    value=build_optimizer(model,g)
    if value.state or any(group['lr']!=1e-6 for group in value.param_groups):raise ValueError('formal optimizer was not reset')
    rank=dist.get_rank();random.seed(SEED+rank);np.random.seed(SEED+rank);torch.manual_seed(SEED+rank)
    if device.type=='cuda':torch.cuda.manual_seed(SEED+rank)
    return value


def execute(config, device, *, stage_root=None, stage_token=None, model_bundle=None, stop_after=None):
    """model_bundle/stop_after are explicit CPU test injection points, never CLI options."""
    rank, world = dist.get_rank(), dist.get_world_size()
    contract, run = config["contract"], Path(config["output_root"]) / "formal"
    g = contract["geometry"]
    if world != g["world_size"] or contract["code"] != code_identity() or contract["recipe"] != RECIPE:
        raise ValueError("training launch/code/recipe differs from CPU admission")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(SEED + rank)
    np.random.seed(SEED + rank)
    torch.manual_seed(SEED + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed(SEED + rank)
    records, stager, pool = None, None, None
    try:
        def verify_inputs():
            if rank == 0:
                if code_identity() != contract["code"]:
                    raise ValueError("training code changed after admission")
                data = verify_dataset(config["data_dir"])
                index = verify_index(config["index_dir"])
                if data["seal_sha256"] != contract["dataset_seal"] or index["seal_sha256"] != contract["index_seal"]:
                    raise ValueError("dataset/index changed after admission")
                if model_bundle is None:
                    if (environment_identity() != contract["environment"] or identity(config["checkpoint"]) != contract["initialization"]):
                        raise ValueError("environment/initialization changed after admission")
                    for path, entry in contract["assets"].items():
                        if identity(path) != entry:
                            raise ValueError(f"model configuration asset changed: {path}")
                    from mizar_s3_data_prepare.io_utils import sha256_file
                    tokens = {p.name: sha256_file(p) for p in sorted(Path(config["text_model_dir"]).glob("*.json"))}
                    if tokens != index["binding"]["tokenizer_files"]:
                        raise ValueError("tokenizer assets changed after indexing")
        collective("GPU-node admission", verify_inputs)
        records = collective("index mmap", lambda: Records(config["index_dir"]))
        if len(records) != g["rows"]:
            raise ValueError("geometry/index row count mismatch")
        if stage_root is not None:
            stager = collective("start raw copy", lambda: Stager(records, stage_root, stage_token,
                                config["stage_workers"]) if rank == 0 else None)
            def finish_stage():
                if rank==0:
                    stager.thread.join()
                    if stager.error or not stager.complete or stager.copied!=len(stager.entries):raise RuntimeError('raw staging incomplete: '+str(stager.error))
                    print(json.dumps(dict(event='AUDIO_STAGING_READY',files=stager.copied,training_started=False)),flush=True)
            collective('complete raw staging before training',finish_stage);dist.barrier()
        model, instance, model_audit = collective("complete FP32 initialization", lambda:
            build(SimpleNamespace(**config), device) if model_bundle is None else model_bundle)
        if model.context_limit != contract["context_limit"] or model.context_limit != records.seal["binding"]["context_limit"]:
            raise ValueError("model/index context mismatch")
        # The shared offline constructor deliberately seeds all models alike.
        # Start rank-specific training/dropout RNG after that construction.
        random.seed(SEED + rank)
        np.random.seed(SEED + rank)
        torch.manual_seed(SEED + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(SEED + rank)
        initial_frozen = frozen_digest(model)
        training_stage=config.get('resume_stage','prepare')
        optimizer=build_optimizer(model,g,training_stage=training_stage)
        step=0;resumed_rng=None
        if config.get('resume_checkpoint'):
            def restore():
                path=Path(config['resume_checkpoint']);checkpoint.assert_latest(path)
                if identity(path)!=config['resume_identity']:raise ValueError('resume checkpoint changed')
                value=torch.load(path,map_location='cpu',weights_only=True)
                position=checkpoint.validate(value,model,optimizer,contract)
                checkpoint.verify_receipt(value,config['output_root'],model,optimizer,contract)
                if identity(path)!=config['resume_identity']:raise ValueError('resume changed while reading')
                if value['progress']['training_stage']!=training_stage:raise ValueError('resume stage differs from admission')
                model.load_state_dict(value['state_dict'],strict=True);optimizer.load_state_dict(value['optimizer'])
                model.preparation_receipt=value['preparation_receipt']
                return position,value['random_state_by_rank'][rank]
            step,resumed_rng=collective('full stage-state restore',restore)
            if step!=config['resume_step']:raise ValueError('resume cursor differs')
        collective('create output stages',lambda:[(Path(config['output_root'])/n).mkdir(parents=True,exist_ok=True) for n in ('preparation','formal')] if rank==0 else None)
        dataset=AudioDataset(records,instance,stage_root);dataset.local=stage_root is not None
        tokenizer=instance.model.text_model.tokenizer
        rng=checkpoint.rng_state(device)
        def probes():
            result={}
            if rank==0:
                model.eval()
                try:
                    for e in range(2):
                        dataset.set_epoch(e)
                        for source,index in records.seal['probe_rows'].items():
                            result[f'E{e+1}:{source}']=source_probe(model,move(collate([dataset[index]],tokenizer),device))
                finally:model.train();dataset.set_epoch(0)
            return result
        audits=collective('source probes',probes);checkpoint.restore_rng(rng,device)
        ddp=DistributedDataParallel(model,device_ids=[device.index] if device.type=='cuda' else None,broadcast_buffers=False,find_unused_parameters=False)
        if resumed_rng is not None:checkpoint.restore_rng(resumed_rng,device)
        pool=ThreadPoolExecutor(max_workers=config['loader_workers'])
        if rank==0:
            write_json(run/f'attempt-{time.time_ns()}.json',config)
            write_json(run/'config_audit.json',dict(status='READY',geometry=g,source_probes=audits,model=model_audit,trainability=model.audit(),frozen_sha256=initial_frozen))
            (run/'trainable_params.txt').write_text('\n'.join(f'{n}\t{p.numel()}\t{list(p.shape)}' for n,p in model.named_parameters() if p.requires_grad)+'\n',encoding='utf-8')
        def stage_folder(stage):return Path(config['output_root'])/('preparation' if stage=='prepare' else 'formal')
        def publish(stage,position):
            def frozen_check():
                model.audit()
                if frozen_digest(model)!=initial_frozen:raise ValueError('permanently frozen parameters changed')
            collective('frozen model audit',frozen_check)
            states=[None]*world;dist.all_gather_object(states,checkpoint.rng_state(device))
            def save():
                if rank==0:
                    value=checkpoint.payload(model,optimizer,contract,position,states,initial_frozen,training_stage=stage)
                    checkpoint.validate(value,model,optimizer,contract,allow_complete=True)
                    checkpoint.save(stage_folder(stage)/'checkpoints'/f'model--step-{position}.ckpt',value)
            collective('CPU snapshot and checkpoint publish',save)
        def smoke(stage,position):
            if device.type!='cuda':return
            path=stage_folder(stage)/'node_smoke.json'
            if position==0:
                from .smoke import node_smoke
                report=node_smoke(ddp,dataset,tokenizer,g,device,collective,optimizer,0,contract=contract,checkpoint_root=stage_folder(stage),training_stage=stage)
                collective('publish stage GPU probe',lambda:write_json(path,dict(status='PASS',training_stage=stage,contract_sha256=digest(contract),**report)) if rank==0 else None)
            else:
                def verify():
                    if rank==0:
                        value=json.loads(path.read_text())
                        if value['status']!='PASS' or value['training_stage']!=stage or value['contract_sha256']!=digest(contract) or value['checkpoint_publish_reload']!='PASS':raise ValueError('missing matching stage GPU probe')
                collective('prior stage GPU probe',verify)
        def one_update(stage,epoch,update,position,order):
            dataset.set_epoch(epoch);indices=update_indices(order,update,rank,g)
            def decode():
                unique=list(dict.fromkeys(i for ids in indices for i in (ids or [0])))
                loaded=dict(zip(unique,pool.map(dataset.__getitem__,unique)))
                return [collate([loaded[i] for i in (ids or [0])],tokenizer) for ids in indices]
            batches=collective('audio decode window',decode);used=stage_lrs_at(position,g,stage)
            if any(group['lr']!=used[group['role']] for group in optimizer.param_groups):raise ValueError('optimizer LR differs')
            loss,gradients,routing=optimizer_update(ddp,batches,[bool(ids) for ids in indices],optimizer,device,collective=collective,detailed=position==0)
            if position==0:write_json(stage_folder(stage)/f'first_gradient_rank{rank}.json',gradients)
            position+=1;set_lrs(optimizer,position,g,training_stage=stage)
            row=dict(step=position,training_stage=stage,epoch=epoch+1,text_epoch=epoch+1,epoch_update=update+1,total_steps=g['prepare_steps'] if stage=='prepare' else g['total_steps'],
                physical_updates=position if stage=='prepare' else g['prepare_steps']+position,loss=loss,lr_used=used,lr_next=stage_lrs_at(position,g,stage),gradient_l2=gradients['l2'],
                gradient_after_clip_l2=gradients['after_clip_l2'],routing=routing,repool=gradients['repool'],repool_gradient_l2=gradients['repool_gradient_l2'],
                gamma_logit_gradient=gradients['gamma_logit_gradient'],effective_global_batch=min(g['global_batch_size'],g['rows']-update*g['global_batch_size']),audio_read_mode='local' if dataset.local else 'shared')
            def journal():
                if rank==0:
                    with (stage_folder(stage)/'metrics.jsonl').open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                    if position%25==0 or position==row['total_steps']:print(json.dumps(row),flush=True)
            collective('durable stage metrics',journal)
            return position,[i for ids in indices for i in ids]
        def stopped(stage,position):
            if stop_after is None:return False
            return (stage,position)==tuple(stop_after) if isinstance(stop_after,(tuple,list)) else stage=='formal' and position>=stop_after
        if training_stage=='prepare':
            if g['prepare_steps']>g['steps_per_epoch']:raise ValueError('preparation prefix exceeds original E1; dataset/geometry invalid')
            collective('preparation journal recovery',lambda:checkpoint.recover_metrics(stage_folder('prepare')/'metrics.jsonl',step) if rank==0 else None)
            smoke('prepare',step)
            prepare_order=epoch_order(g['rows'],0)
            for update in range(step,g['prepare_steps']):
                step,_=one_update('prepare',0,update,step,prepare_order)
                if step in g['prepare_checkpoint_steps']:publish('prepare',step)
                if stopped('prepare',step):return dict(status='INTERRUPTED_TEST',training_stage='prepare',step=step)
            prepared=stage_folder('prepare')/'checkpoints'/f"model--step-{g['prepare_steps']}.ckpt"
            dist.barrier()
            # No model construction/install/copy at reset. All learned tensors stay.
            before=checkpoint.model_digest(model);objects=tuple(id(p) for p in model.parameters())
            optimizer=reset_for_formal(model,optimizer,g,device)
            if checkpoint.model_digest(model)!=before or tuple(id(p) for p in model.parameters())!=objects:raise ValueError('model changed at reset')
            receipt=dict(steps=g['prepare_steps'],checkpoint=str(prepared.resolve()),checkpoint_identity=identity(prepared),model_sha256=before,
                reset_seed=SEED,optimizer_reset=True,rng_reset=True,data_cursor_reset=True)
            model.preparation_receipt=receipt;dataset.set_epoch(0);step=0;training_stage='formal'
            collective('formal journal reset/recovery',lambda:checkpoint.recover_metrics(run/'metrics.jsonl',0) if rank==0 else None)
            publish('formal',0)
            collective('publish reset receipt',lambda:write_json(run/'reset_receipt.json',receipt) if rank==0 else None)
            if stopped('formal',0):return dict(status='INTERRUPTED_TEST',training_stage='formal',step=0)
        collective('formal journal recovery',lambda:checkpoint.recover_metrics(run/'metrics.jsonl',step) if rank==0 else None)
        smoke('formal',step)
        epoch,offset=cursor(step,g)
        consumed=0
        for current_epoch in range(epoch,EPOCHS):
            dataset.set_epoch(current_epoch);order=epoch_order(g['rows'],current_epoch)
            start=offset if current_epoch==epoch else 0;seen=[]
            for update in range(start,g['steps_per_epoch']):
                step,actual=one_update('formal',current_epoch,update,step,order);seen.extend(actual);consumed+=len(actual)
                if step in g['checkpoint_steps']:publish('formal',step)
                if stopped('formal',step):return dict(status='INTERRUPTED_TEST',training_stage='formal',step=step)
            expected=[i for u in range(start,g['steps_per_epoch']) for ids in update_indices(order,u,rank,g) for i in ids]
            if seen!=expected or len(seen)!=len(set(seen)):raise ValueError('formal no-replacement coverage differs')
            write_json(run/f'epoch{current_epoch+1}_rank{rank}_from{start}.json',dict(status='PASS',rows=len(seen),unique_rows=len(set(seen)),coverage_sha256=digest(seen)))
        if step!=g['total_steps']:raise ValueError('wrong formal two-epoch horizon')
        def final():
            model.audit()
            if frozen_digest(model)!=initial_frozen:raise ValueError('frozen state changed')
            if rank==0:
                verify_inputs();path=run/'checkpoints'/f'model--step-{step}.ckpt'
                saved=torch.load(path,map_location='cpu',weights_only=True)
                checkpoint.validate(saved,model,optimizer,contract,allow_complete=True)
                checkpoint.verify_receipt(saved,config['output_root'],model,optimizer,contract)
                for n,v in model.state_dict().items():
                    if not torch.equal(v.detach().cpu(),saved['state_dict'][n]):raise ValueError('final saved value differs: '+n)
                write_json(run/'training_report.json',dict(status='PASS',route=RECIPE['route'],geometry=g,optimizer_steps=step,prepare_optimizer_steps=g['prepare_steps'],
                    physical_optimizer_updates=step+g['prepare_steps'],checkpoint=str(path),checkpoint_reload='PASS',optimizer_cycles=2,epochs=2,text_epochs=[1,2],
                    complete_all_epochs_coverage=True,dataset_rows=g['rows'],total_training_rows=2*g['rows'],
                    prepare_training_rows=sum(min(g['global_batch_size'],g['rows']-u*g['global_batch_size']) for u in range(g['prepare_steps'])),
                    preparation_receipt=model.preparation_receipt,frozen_sha256=initial_frozen,precision='float32',contract_sha256=digest(contract)))
        collective('final reload and lineage validation',final)
        return dict(status='PASS',step=step,new_rank_rows=consumed)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        if stager is not None:
            stager.close()
        if records is not None:
            records.close()


def report_failure(config, rank, failure_traceback):
    """A diagnostic-write error must never hide the original training error."""
    path = Path(config["output_root"]) / "formal" / f"failure_rank{rank}.json"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"status": "FAILED", "rank": rank, "traceback": failure_traceback})
        return path
    except Exception as error:
        print(f"[samsone-ft] failure report could not be written: {path}: {type(error).__name__}: {error}",
              file=sys.stderr, flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stage-root", required=True)
    p.add_argument("--stage-token", required=True)
    args = p.parse_args()
    config = load_sealed(args.config)
    if config["contract"]["geometry"] != geometry(config["contract"]["geometry"]["rows"]):
        raise ValueError("production requires fixed 8-GPU/micro4/GA4 recipe")
    local = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != WORLD_SIZE or not torch.cuda.is_available():
        raise RuntimeError("use the 8-GPU vc wrapper for production training")
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60))
    try:
        execute(config, device, stage_root=args.stage_root, stage_token=args.stage_token)
    except Exception:
        report_failure(config, dist.get_rank(), traceback.format_exc())
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
