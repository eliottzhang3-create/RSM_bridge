"""Explicit CPU numerical fixture for exercising production worker orchestration.

Only CUDA/model operations are replaced. Journals, caches, selection, barriers,
process binding and the production worker phase loops execute unchanged.
"""
import importlib.util
import sys
import sysconfig
from pathlib import Path
definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
from samsone_analysis.device import bind
binding=bind()
import torch
from unittest.mock import patch
from types import SimpleNamespace
from samsone_analysis import arguments,runtime,worker


class FixtureRuntime:
    def __init__(self):self.lm=SimpleNamespace(config=SimpleNamespace(hidden_size=576,vocab_size=34111))
    def prefix(self,r):
        return dict(prefix=torch.ones(1,53,576,dtype=torch.bfloat16),mask=torch.ones(1,53,dtype=torch.long),
                    index=torch.tensor(r['index']),silent=torch.tensor(False))
    def validate_prefix(self,value,r):
        if int(value['index'])!=r['index']:raise ValueError('fixture prefix index changed')
    def silence(self,value):return dict(value,silent=torch.tensor(True))
    def controls(self,value,**kwargs):return dict(status='PASS',fixture=True)
    def forward(self,value,*,capture=None,patch_layer=None,patch=None,drop=()):
        index=int(value['index']);clean_correct=index<3
        correct=clean_correct and (not bool(value['silent']) or patch_layer is not None)
        logits=torch.zeros(34111,dtype=torch.bfloat16);logits[55 if correct else 56]=4
        states=torch.ones(30,1,576,dtype=torch.bfloat16) if capture=='text' else torch.ones(30,3,576,dtype=torch.float32) if capture=='pooled' else None
        return logits,states


if __name__=='__main__':
    torch.set_num_threads(1)
    a=arguments.parse()
    audit=dict(checkpoint_sha256='fixture_checkpoint',destination_dtype='bfloat16',physical_layers=30)
    with patch.object(runtime,'load',return_value=(FixtureRuntime(),audit)),patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(name='RTX 3090 CPU FIXTURE',uuid=f'fixture-{binding["rank"]}')):
        worker.run(a,binding)
