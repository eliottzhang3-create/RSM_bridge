"""Pass-local additive LoRA; native weight objects and state names stay intact."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
           'mlp.gate_proj','mlp.up_proj','mlp.down_proj')
BANKS = ('pass2','pass3')
RANK, ALPHA, SCALE = 8, 32.0, 4.0


class LoRABank(nn.Module):
    def __init__(self, incoming, outgoing, device):
        super().__init__()
        self.A = nn.Parameter(torch.empty(RANK, incoming, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(outgoing, RANK, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return F.linear(F.linear(x, self.A), self.B) * SCALE


class PassLoRALinear(nn.Module):
    def __init__(self, native):
        super().__init__()
        if type(native) is not nn.Linear or native.weight.dtype != torch.float32:
            raise ValueError('LoRA requires native FP32 linear projection')
        self.in_features, self.out_features = native.in_features, native.out_features
        self.weight, self.bias = native.weight, native.bias
        self.lora_banks = nn.ModuleDict({name:LoRABank(self.in_features,self.out_features,self.weight.device)
                                       for name in BANKS})
        self.active_bank = None

    def forward(self, x):
        result = F.linear(x, self.weight, self.bias)
        if self.active_bank is not None:
            result = result + self.lora_banks[self.active_bank](x)
        return result


def modules(layer):
    return [layer.get_submodule(name) for name in TARGETS]


def install(layers):
    # Do not consume baseline training RNG. Every A is independently drawn
    # within this one context; only B and the separate step vectors are zero.
    if any(p.device.type != 'cpu' for layer in layers for p in layer.parameters()):
        raise ValueError('install adapters on CPU before moving the full model')
    with torch.random.fork_rng(devices=[]):
        for layer in layers:
            for name in TARGETS:
                parent_name, attribute = name.rsplit('.',1)
                parent = layer.get_submodule(parent_name)
                setattr(parent, attribute, PassLoRALinear(getattr(parent, attribute)))


@contextmanager
def bank_context(layer, bank):
    if bank is not None and bank not in BANKS:
        raise ValueError('unknown loop LoRA bank')
    values = modules(layer)
    if any(not isinstance(value,PassLoRALinear) or value.active_bank is not None for value in values):
        raise ValueError('invalid or already active LoRA context')
    try:
        for value in values:value.active_bank=bank
        yield
    finally:
        for value in values:value.active_bank=None


def audit(decoder):
    width = decoder.config.hidden_size
    inventory, count = [], 0
    for i, layer in enumerate(decoder.layers):
        for name in TARGETS:
            value = layer.get_submodule(name)
            if 13 <= i < 25:
                if (not isinstance(value,PassLoRALinear) or value.active_bank is not None
                        or tuple(value.lora_banks) != BANKS):
                    raise ValueError('LoRA physical scope/bank/context inventory differs')
                for bank in value.lora_banks.values():
                    if bank.A.shape != (RANK,value.in_features) or bank.B.shape != (value.out_features,RANK):
                        raise ValueError('LoRA rank or projection dimensions differ')
                    count += bank.A.numel()+bank.B.numel()
                inventory.append((i,name))
            elif isinstance(value,PassLoRALinear):
                raise ValueError('LoRA outside L14..25')
    if (len(inventory)!=84 or set(decoder.step_biases)!=set(BANKS)
            or any(p.shape!=(width,) for p in decoder.step_biases.values())):
        raise ValueError('LoRA or step-bias inventory differs')
    if width==960 and count+2*width!=3258240:
        raise ValueError('full-width extra parameter count differs')
    return dict(lora=count,step_bias=2*width)
