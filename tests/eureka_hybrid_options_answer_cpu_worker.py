"""Two-rank Gloo fixture using the actual Eureka native trainer and BF16 path."""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from validate_eureka_hybrid_options_answer import setup
setup()
import torch
import torch.distributed as dist
from eureka_hybrid_options_answer_fixture import tiny_bundle
from eureka_s2_l9_15attn2_l18_26x2_options_answer.train import execute


def reduction_control():
    """Actual DDP update vs hand-calculated unequal-token/empty-micro result."""
    from eureka_s2_l9_15attn2_l18_26x2_options_answer.train import optimizer_update
    class Terms(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p=torch.nn.Parameter(torch.tensor(.3))
        def forward(self,batch):
            c=batch['coefficient'];u=batch['tokens']
            return dict(letter_sums=self.p*torch.stack((c,c+1,c+2)),text_sum=self.p.square()*u,
                        raw_metrics_sums=torch.zeros(3,5))
    rank=dist.get_rank()
    toy=torch.nn.parallel.DistributedDataParallel(Terms())
    optimizer=torch.optim.SGD(toy.module.parameters(),lr=.1)
    coefficients=(1.,2.) if rank==0 else (3.,99.)
    counts=(2,4) if rank==0 else (3,7)
    batches=[dict(coefficient=torch.tensor(c),tokens=torch.tensor(u),
        labels=torch.tensor([[-100]+[10]*(u+1)])) for c,u in zip(coefficients,counts)]
    value,audit=optimizer_update(toy,batches,[True,rank==0],optimizer,torch.device('cpu'))
    # N=3, U=9; letter gradient=(1+2+3)/3 + .29 + 2*.64=3.57;
    # text gradient=2*.3=.6, global preclip gradient=4.17.
    assert abs(audit['l2']-4.17)<2e-6,audit
    assert abs(value-(.3*3.57+.09))<2e-6,value
    assert abs(float(toy.module.p.detach())-.2)<2e-6,toy.module.p
    assert audit['loss_terms']['actual_global_samples']==3
    assert audit['loss_terms']['actual_remaining_answer_tokens']==9

if __name__ == '__main__':
    config = json.loads(Path(sys.argv[1]).read_text())
    dist.init_process_group('gloo')
    try:
        reduction_control()
        execute(config,torch.device('cpu'),model_bundle=tiny_bundle(),
                stop_after=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    finally:
        dist.destroy_process_group()
