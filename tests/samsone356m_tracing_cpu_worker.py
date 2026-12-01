"""Explicit model/CUDA fixture; actual eight-process Gloo tracing and journals."""
import importlib.util
import sys
import sysconfig
from pathlib import Path
definition=importlib.util.spec_from_file_location('code',Path(sysconfig.get_path('stdlib'))/'code.py')
module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module);sys.modules['code']=module
from samsone356m_tracing.device import bind
binding=bind()
print('FIXTURE_BOUND',binding,flush=True)
import os
import torch
from unittest.mock import patch
from types import SimpleNamespace
from samsone356m_tracing import arguments,runtime,worker,storage


class FixtureRuntime:
    def __init__(self):
        self.lm=SimpleNamespace(config=SimpleNamespace(hidden_size=960,vocab_size=34111))
        self.patch_calls={}
    def prefix(self,r):
        return dict(prefix=torch.ones(1,53,960,dtype=torch.bfloat16),mask=torch.ones(1,53,dtype=torch.long),
                    index=torch.tensor(r['index']),silent=torch.tensor(False))
    def validate_prefix(self,value,r):
        if int(value['index'])!=r['index']:raise ValueError('fixture prefix index changed')
    def silence(self,value):return dict(value,silent=torch.tensor(True))
    def controls(self,value,**kwargs):return dict(status='PASS',fixture=True)
    def forward(self,value,*,capture=None,patch_layer=None,patch=None):
        if patch_layer==8 and binding['rank']==0 and os.environ.get('SAMSONE356_TEST_INTERRUPT')=='1':
            storage.write_json(arguments.parse().output_dir/'fixture_interruption_ready.json',{'layer':8})
            raise RuntimeError('explicit injected interruption after seven completed layers')
        if patch_layer is not None:self.patch_calls[patch_layer]=self.patch_calls.get(patch_layer,0)+1
        index=int(value['index']);correct=index<3 and (not bool(value['silent']) or patch_layer is not None)
        logits=torch.zeros(34111,dtype=torch.bfloat16);logits[55 if correct else 56]=4
        return logits,torch.ones(32,1,960,dtype=torch.bfloat16) if capture=='text' else None


if __name__=='__main__':
    torch.set_num_threads(1);a=arguments.parse();rt=FixtureRuntime()
    print('FIXTURE_START',binding['rank'],flush=True)
    audit=dict(checkpoint_sha256='fixture_checkpoint',destination_dtype='bfloat16',physical_layers=32)
    try:
        with patch.object(runtime,'load',return_value=(rt,audit)),patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(name='RTX 3090 CPU FIXTURE',uuid=f'fixture-{binding["rank"]}')):
            worker.run(a,binding)
    finally:
        storage.write_json(a.output_dir/f'fixture_calls_rank{binding["rank"]}.json',rt.patch_calls)
