"""One additive r8/alpha16 bank, active only in the second shared Core pass."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.nn import functional as F
from .contract import LORA

TARGETS=tuple(LORA['targets'])
RANK,SCALING=LORA['rank'],LORA['scaling']


class Loop2Linear(nn.Module):
    def __init__(self,base,generator=None):
        super().__init__()
        if type(base) is not nn.Linear or base.weight.dtype!=torch.float32 or base.weight.device.type!='cpu':
            raise ValueError('install one LoRA bank on native CPU FP32 Linear only')
        self.in_features,self.out_features=base.in_features,base.out_features
        self.weight,self.bias=base.weight,base.bias
        self.lora_A=nn.Parameter(torch.empty(RANK,self.in_features,dtype=torch.float32))
        self.lora_B=nn.Parameter(torch.zeros(self.out_features,RANK,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5),generator=generator)
        self.active=False

    def forward(self,x):
        value=F.linear(x,self.weight,self.bias)
        if self.active:value=value+SCALING*F.linear(F.linear(x,self.lora_A),self.lora_B)
        return value


def modules(layer):return [layer.get_submodule(n) for n in TARGETS]


def install(core):
    if any(isinstance(m,Loop2Linear) for m in core.modules()):raise ValueError('refusing to reinstall LoRA')
    generator=torch.Generator(device='cpu').manual_seed(1234)
    with torch.random.fork_rng(devices=[]):
        for i in LORA['layers']:
            layer=core.layers[i]
            for target in TARGETS:
                parent,attr=target.rsplit('.',1);owner=layer.get_submodule(parent)
                setattr(owner,attr,Loop2Linear(getattr(owner,attr),generator))
    validate(core)


@contextmanager
def context(layer,loop):
    values=modules(layer)
    if loop not in (0,1) or any(not isinstance(m,Loop2Linear) or m.active for m in values):
        raise ValueError('invalid/nested Loop2 LoRA context')
    try:
        for m in values:m.active=loop==1
        yield
    finally:
        for m in values:m.active=False


def validate(core):
    count=0;seen=set()
    for i,layer in enumerate(core.layers):
        for name in TARGETS:
            m=layer.get_submodule(name)
            if i not in LORA['layers']:
                if isinstance(m,Loop2Linear):raise ValueError('LoRA outside L14..28')
                continue
            if not isinstance(m,Loop2Linear) or m.active:raise ValueError('LoRA inventory/context differs')
            if m.lora_A.shape!=(RANK,m.in_features) or m.lora_B.shape!=(m.out_features,RANK):raise ValueError('LoRA dimensions differ')
            for p in (m.lora_A,m.lora_B):
                if id(p) in seen:raise ValueError('duplicate LoRA Parameter')
                seen.add(id(p));count+=p.numel()
    if len(seen)!=210 or (core.config.hidden_size==960 and count!=2035200):raise ValueError('LoRA production inventory differs')
    return count
