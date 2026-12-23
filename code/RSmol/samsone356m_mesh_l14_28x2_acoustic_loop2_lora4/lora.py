"""One LoRA branch, invoked only by the second shared Core call."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .contract import LORA

class Loop2Linear(nn.Linear):
    def __init__(self,base):
        nn.Module.__init__(self)
        self.in_features,self.out_features=base.in_features,base.out_features
        self.weight,self.bias=base.weight,base.bias
        self.loop_index=None;self._is_hf_initialized=True
        self.lora_A=nn.Parameter(torch.empty(LORA['rank'],base.in_features,dtype=torch.float32,device='cpu'))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,LORA['rank'],dtype=torch.float32,device='cpu'))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
        self.lora_A.data=self.lora_A.data.to(base.weight.device);self.lora_B.data=self.lora_B.data.to(base.weight.device)
    def forward(self,x):
        if self.loop_index not in (0,1):raise RuntimeError('explicit Core loop selection required')
        y=F.linear(x,self.weight,self.bias)
        return y if self.loop_index==0 else y+2.*F.linear(F.linear(x,self.lora_A),self.lora_B)

def install(core):
    objects=dict(core.named_parameters());old=dict(core.state_dict())
    with torch.random.fork_rng(devices=[]):
        for i in LORA['layers']:
            layer=core.layers[i]
            for name in LORA['targets']:
                parent,attr=name.rsplit('.',1);container=layer.get_submodule(parent);base=getattr(container,attr)
                if type(base) is not nn.Linear:raise ValueError('refusing adapted projection')
                setattr(container,attr,Loop2Linear(base))
    state=core.state_dict();params=dict(core.named_parameters())
    if any(params[n] is not p or not torch.equal(state[n],old[n]) for n,p in objects.items()):raise ValueError('LoRA altered inherited values/objects')
    validate(core)

def call(layer,loop,callback):
    modules=[layer.get_submodule(n) for n in LORA['targets']]
    if loop not in (0,1) or any(not isinstance(m,Loop2Linear) or m.loop_index is not None for m in modules):raise RuntimeError('invalid/nested LoRA scope')
    try:
        for m in modules:m.loop_index=loop
        return callback()
    finally:
        for m in modules:m.loop_index=None

def validate(core):
    modules=[m for m in core.modules() if isinstance(m,Loop2Linear)]
    if len(modules)!=105 or any(m.loop_index is not None for m in modules):raise ValueError('requires105 idle second-loop LoRA projections')
    count=sum(m.lora_A.numel()+m.lora_B.numel() for m in modules)
    if core.config.hidden_size==960 and count!=LORA['parameters']:raise ValueError('LoRA inventory differs')
    for i,layer in enumerate(core.layers):
        for name in LORA['targets']:
            if isinstance(layer.get_submodule(name),Loop2Linear)!=(i in LORA['layers']):raise ValueError('LoRA outside Core')
    return dict(projections=105,parameters=count,loop=1,rank=8,alpha=16)
