"""Pass-local additive LoRA; native weight objects and state names stay intact."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
           'mlp.gate_proj','mlp.up_proj','mlp.down_proj')
BANKS = ('pass2','pass3')
RANK, ALPHA, SCALE = 8, 16.0, 2.0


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


class DeltaReentry(nn.Module):
    """Previous-input residual; shared P then RMSNorm, independent b2/b3 and e2/e3."""
    def __init__(self, width):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(width,width,bias=False,dtype=torch.float32,device='cpu')
            nn.init.eye_(self.projection.weight)
        self.norm = nn.RMSNorm(width,eps=1e-5,dtype=torch.float32,device='cpu')
        self.beta_logits = nn.ParameterDict({name:nn.Parameter(torch.full((width,),initial))
            for name,initial in zip(BANKS,(-1.0,-2.0))})
        self.step_biases = nn.ParameterDict({name:nn.Parameter(torch.zeros(width)) for name in BANKS})

    def enter(self, previous_input,previous_output,bank,return_parts=False):
        if bank not in BANKS or previous_input.shape!=previous_output.shape:
            raise ValueError('delta reentry requires matching input/output of the previous pass')
        delta = previous_output-previous_input
        projected = self.projection(delta)
        normalized = self.norm(projected)
        beta = torch.sigmoid(self.beta_logits[bank])
        update = beta*normalized
        result = previous_input+update+self.step_biases[bank]
        if return_parts:
            return result,dict(delta=delta,projected=projected,normalized=normalized,beta=beta,update=update)
        return result


def audit(decoder):
    width = decoder.config.hidden_size
    inventory,count = [],0
    for i,layer in enumerate(decoder.layers):
        for name in TARGETS:
            value = layer.get_submodule(name)
            if 13<=i<28:
                if (not isinstance(value,PassLoRALinear) or value.active_bank is not None
                        or tuple(value.lora_banks)!=BANKS):
                    raise ValueError('LoRA physical scope/bank/context inventory differs')
                for bank in value.lora_banks.values():
                    if bank.A.shape!=(RANK,value.in_features) or bank.B.shape!=(value.out_features,RANK):
                        raise ValueError('LoRA rank or projection dimensions differ')
                    count+=bank.A.numel()+bank.B.numel()
                inventory.append((i,name))
            elif isinstance(value,PassLoRALinear):
                raise ValueError('LoRA outside L14..28')
    re=decoder.reentry
    if (len(inventory)!=105 or set(re.step_biases)!=set(BANKS) or set(re.beta_logits)!=set(BANKS)
            or any(p.shape!=(width,) for p in [*re.step_biases.values(),*re.beta_logits.values()])
            or re.projection.weight.shape!=(width,width) or re.projection.bias is not None
            or re.norm.weight.shape!=(width,) or re.norm.eps!=1e-5):
        raise ValueError('delta reentry or LoRA inventory differs')
    reentry_count=width*width+5*width
    if width==960 and (count!=4070400 or reentry_count!=926400):
        raise ValueError('production adapter parameter count differs')
    return dict(lora=count,reentry=reentry_count)
