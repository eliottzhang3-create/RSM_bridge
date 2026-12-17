"""Independent global objective vs actual two-rank GA/DDP, forced sparse routes."""
from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from test_samsone_spri_nonloop import tiny_bundle
from samsone_spri_nonloop_baseline import contract,optimization,model
from samsone_spri_nonloop_baseline.train import collective


def batch(post):
    from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
    return {"audio_features_batch":{"input_features":torch.ones(1,50,384)*.2},
            "metadata_batch":{AUDIO_TO_SAMPLE_ASSIGNMENT_KEY:torch.tensor([0])},
            "pre_audio_tokens_batch":{"input_ids":torch.zeros(1,0,dtype=torch.long),"attention_mask":torch.zeros(1,0,dtype=torch.long)},
            "post_audio_tokens_batch":{"input_ids":torch.tensor([post]),"attention_mask":torch.ones(1,len(post),dtype=torch.long)},
            "response_mask_batch":torch.tensor([[0]+[1]*(len(post)-1)])}


def force_routes(wrapped,rank_box):
    handles=[]
    for block in wrapped.moes:
        def hook(_module,_args,output,block=block):
            # Depends on this batch's valid length, never call count: replay is identical.
            side=(int(block.valid_mask.sum())+rank_box[0])%2
            bias=output.new_tensor([12.,11.,-12.,-11.] if side else [-12.,-11.,12.,11.])
            return output+bias
        handles.append(block.router.register_forward_hook(hook))
    return handles


def run(text_dir,output):
    rank=dist.get_rank();device=torch.device("cpu")
    wrapped=tiny_bundle(text_dir)[0]
    force_routes(wrapped,[rank])
    ddp=DistributedDataParallel(wrapped,broadcast_buffers=False,find_unused_parameters=False)
    g=contract.geometry(5,2,1,2)
    optimizer=optimization.build_optimizer(wrapped,g)
    reference=tiny_bundle(text_dir)[0] if rank==0 else None
    refopt=optimization.build_optimizer(reference,g) if rank==0 else None
    rank_box=[0]
    if rank==0:force_routes(reference,rank_box)
    a,b=batch([10,20,0]),batch([10,20,30,0])
    windows=[[[a,b],[b,a]],[[a],[a]]]
    real_flags=[[[True,True],[True,True]],[[True],[False]]]
    results=[]
    for step,(window,flags) in enumerate(zip(windows,real_flags)):
        expected_norm=0.;expected_counts=None;expected_ratios={}
        if rank==0:
            refopt.zero_grad(set_to_none=True)
            outputs=[]
            for rr in range(2):
                rank_box[0]=rr
                for item,real in zip(window[rr],flags[rr]):
                    if real:outputs.append(reference(item))
            total=sum(int(v["answer_tokens"]) for v in outputs)
            ce=sum(v["ce_sum"] for v in outputs)/total
            aux=sum(.01*v["lb"]+.0001*v["z"] for v in outputs)/len(outputs)
            params=[(n,p) for n,p in reference.named_parameters() if p.requires_grad]
            cg=torch.autograd.grad(ce,[p for n,p in params],retain_graph=True,allow_unused=True)
            ag=torch.autograd.grad(aux,[p for n,p in params],retain_graph=True,allow_unused=True)
            for group in ("all_active","router"):
                pairs=[(c,z) for (n,p),c,z in zip(params,cg,ag) if group=="all_active" or model.parameter_role(n,p)=="router"]
                c=sum(float(v.double().square().sum()) for v,z in pairs if v is not None)**.5
                z=sum(float(z.double().square().sum()) for v,z in pairs if z is not None)**.5
                expected_ratios[group]=z/(c+1e-12)
            (ce+aux).backward()
            expected_norm=float(torch.nn.utils.clip_grad_norm_([p for n,p in params],1.,error_if_nonfinite=True))
            expected_counts=sum(v["counts"] for v in outputs).tolist()
            refopt.step()
        dist.barrier()
        metrics,audit=optimization.optimizer_update(ddp,window[rank],flags[rank],optimizer,device,g,step,collective,diagnose=True)
        def compare():
            if rank==0:
                if abs(audit["l2"]-expected_norm)>2e-4:raise AssertionError((audit["l2"],expected_norm))
                if metrics["routing_counts"]!=expected_counts:raise AssertionError("padding/dummy entered route counts")
                for name,p in wrapped.named_parameters():
                    torch.testing.assert_close(p,dict(reference.named_parameters())[name],rtol=2e-5,atol=2e-7,msg=name)
                for group,expected in expected_ratios.items():
                    actual=audit["gradient_ratio"][group]["aux_over_ce"]
                    if abs(actual-expected)>max(2e-5,abs(expected)*.005):raise AssertionError((group,actual,expected))
                results.append({"step":step+1,"global_answer_tokens":metrics["global_answer_tokens"],
                                "microbatches":metrics["nonempty_rank_microbatches"],"gradient_norm":audit["l2"],
                                "independent_gradient_norm":expected_norm,"ratios":audit["gradient_ratio"]})
        collective("independent global gradient reference",compare)
        optimization.set_lrs(optimizer,step+1,g)
        if rank==0:optimization.set_lrs(refopt,step+1,g)
    if rank==0:
        Path(output).write_text(json.dumps({"status":"PASS","checks":results})+"\n")
        print("FORCED_SPARSE_DDP_GLOBAL_GRADIENT_PASS",flush=True)
