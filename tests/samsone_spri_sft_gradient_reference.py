"""Independent global CE vs actual GA/DDP: sparse routing and an empty tail rank."""
from pathlib import Path
import json
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from samsone_spri_sft_fixture import modules,tiny_bundle
from samsone_spri_nonloop_gradient_reference import batch,force_routes


def run(config):
    m = modules(config["arm"]); rank = dist.get_rank(); device = torch.device("cpu")
    wrapped = tiny_bundle(config["text_model_dir"],config["arm"],learned=True)[0]
    force_routes(wrapped,[rank])
    ddp = DistributedDataParallel(wrapped,broadcast_buffers=False,find_unused_parameters=False)
    g = m.contract.geometry(5,2,1,2)
    optimizer = m.optimization.build_optimizer(wrapped,g)
    reference = tiny_bundle(config["text_model_dir"],config["arm"],learned=True)[0] if rank==0 else None
    refopt = m.optimization.build_optimizer(reference,g) if rank==0 else None
    rank_box = [0]
    if rank==0: force_routes(reference,rank_box)
    a,b = batch([10,20,0]),batch([10,20,30,0])
    windows = [[[a,b],[b,a]],[[a],[a]]]
    flags = [[[True,True],[True,True]],[[True],[False]]]
    checks = []
    for step,(window,active) in enumerate(zip(windows,flags)):
        if rank==0:
            refopt.zero_grad(set_to_none=True); outputs = []
            for rr in range(2):
                rank_box[0] = rr
                for item,real in zip(window[rr],active[rr]):
                    if real: outputs.append(reference(item))
            total = sum(int(x["answer_tokens"]) for x in outputs)
            ce = sum(x["ce_sum"] for x in outputs)/total
            ce.backward()
            expected_norm = float(torch.nn.utils.clip_grad_norm_([p for p in reference.parameters() if p.requires_grad],1.))
            counts = sum(x["counts"] for x in outputs).tolist(); refopt.step()
        dist.barrier()
        metrics,audit = m.optimization.optimizer_update(ddp,window[rank],active[rank],optimizer,device,g,step,
                                                       m.train.collective,diagnose=True)
        def compare():
            if rank==0:
                if abs(audit["l2"]-expected_norm)>2e-4: raise AssertionError((audit["l2"],expected_norm))
                if metrics["routing_counts"]!=counts: raise AssertionError("dummy/padding counted")
                if metrics["global_answer_tokens"]!=total: raise AssertionError("global token denominator")
                if metrics["loss"]!=metrics["ce"]: raise AssertionError("aux entered loss")
                for name,p in wrapped.named_parameters():
                    torch.testing.assert_close(p,dict(reference.named_parameters())[name],rtol=2e-5,atol=2e-7,msg=name)
                checks.append({"step":step+1,"tokens":total,"nonempty_rank_micros":metrics["nonempty_rank_microbatches"],
                               "aux_over_ce":audit["gradient_ratio"]["router"]["aux_over_ce"]})
        m.train.collective("independent global CE gradient",compare)
        m.optimization.set_lrs(optimizer,step+1,g)
        if rank==0: m.optimization.set_lrs(refopt,step+1,g)
    if rank==0: Path(config["reference_output"]).write_text(json.dumps({"status":"PASS","checks":checks})+"\n")
