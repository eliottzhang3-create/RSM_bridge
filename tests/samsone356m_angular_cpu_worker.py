"""Explicit CPU/CUDA/model fixture for the real production four-worker loop."""
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/RSmol'))
from samsone356m_angular.device import device_binding
binding=device_binding(os.environ)
import torch
torch.set_num_threads(1)
from samsone356m_angular import arguments, worker, runtime


class FixtureRuntime:
    lm=SimpleNamespace(config=SimpleNamespace(hidden_size=960,vocab_size=34111))

    def prefix(self, r):return dict(prefix=torch.ones(1,53,960,dtype=torch.bfloat16)*(.5+r['index']/10000),mask=torch.ones(1,53))
    def controls_boundaries(self, _):return dict(status='PASS',fixture='EXPLICIT_MODEL_CUDA_FIXTURE')
    def boundaries(self, value):
        if os.environ.get('FIXTURE_RESUMED')=='1':raise AssertionError('resume unexpectedly performed model forward')
        t=torch.arange(33).float();theta=(1-torch.exp(-t/5))*2+t/60
        states=torch.zeros(33,960)
        states[:,0]=torch.cos(theta)*(1+t/32);states[:,1]=torch.sin(theta)*(1+t/32)
        states[:,2:]=value['prefix'][0,-1,2:][None,:].float()*.01
        logits=torch.zeros(34111,dtype=torch.bfloat16);logits[55]=2.;logits[56]=1.
        return logits,states.bfloat16()


if __name__=='__main__':
    a=arguments.parse();audit=dict(checkpoint_sha256='fixture_checkpoint',destination_dtype='bfloat16',physical_layers=32)
    with patch.object(runtime,'load',return_value=(FixtureRuntime(),audit)),patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(name='RTX 3090 EXPLICIT CPU FIXTURE',uuid=f'fixture-{binding["rank"]}')):
        worker.run(a,binding)
