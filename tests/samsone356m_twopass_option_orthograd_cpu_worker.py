"""Real two-process CPU Gloo; explicit tiny audio and native32 LM fixtures."""
import importlib.util
from pathlib import Path
import sys
import sysconfig
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules['code']=module
find=importlib.util.find_spec
with patch('importlib.util.find_spec',lambda name,*a,**kw:None if name=='torchaudio.lib._torchaudio' else find(name,*a,**kw)):
    import torchaudio
import json
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from test_samsone356m_twopass_option_orthograd import tiny_bundle
from samsone356m_s2_twopass_option_orthograd.train import execute,optimizer_update


def independent_reduction_check():
    class Toy(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor(1.))
        def forward(self,batch):
            c=batch['coefficient'];p=self.weight*c
            return dict(letter_sums=p*torch.tensor([1.,2.]),text_sum=4*p,
                raw_metrics_sums=torch.zeros(2,5),ratio_sums=torch.zeros(1),ratio_counts=torch.zeros(1))
    toy=Toy();ddp=DistributedDataParallel(toy)
    def batch(mask,c):return dict(response_mask_batch=torch.tensor(mask),coefficient=torch.tensor(float(c)))
    if dist.get_rank()==0:
        batches=[batch([[0,1,1,1],[0,1,1,0]],1),batch([[0,1,1]],1000)]
        active=[True,False]
    else:
        batches=[batch([[0,1,1,1]],2),batch([[0,1,1,1,1]],3)]
        active=[True,True]
    value,_,split=optimizer_update(ddp,batches,active,torch.optim.SGD(toy.parameters(),lr=.1),torch.device('cpu'))
    expected=(.2+2*.8)*6/4+4*6/8
    torch.testing.assert_close(toy.weight,torch.tensor(1-.1*expected),atol=2e-7,rtol=1e-6)
    assert abs(value-expected)<1e-6 and split['actual_samples']==4 and split['actual_remaining_tokens']==8
    dist.barrier()
    class NoText(Toy):
        def forward(self,batch):
            terms=super().forward(batch);terms['text_sum']=terms['text_sum']*0
            return terms
    toy=NoText();ddp=DistributedDataParallel(toy)
    batches=[batch([[0,1]],dist.get_rank()+1),batch([[0,1]],1000)]
    value,_,split=optimizer_update(ddp,batches,[True,False],torch.optim.SGD(toy.parameters(),lr=.1),torch.device('cpu'))
    expected=(.2+2*.8)*3/2
    torch.testing.assert_close(toy.weight,torch.tensor(1-.1*expected),atol=2e-7,rtol=1e-6)
    assert abs(value-expected)<1e-6 and split['actual_samples']==2 and split['actual_remaining_tokens']==0
    assert split['text_loss']==0 and set(split['raw_metrics_by_exit'])=={'T1','T2'}
    dist.barrier()


if __name__=='__main__':
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=os.environ['LN_TEST_STORE'],
        rank=int(os.environ['LN_TEST_RANK']),world_size=2)
    try:
        independent_reduction_check()
        config=json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))
        execute(config,torch.device('cpu'),model_bundle=tiny_bundle(config['text_model_dir']),
            stop_after=int(sys.argv[2]) if len(sys.argv)>2 else None)
    finally:dist.destroy_process_group()
