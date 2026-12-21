"""Adopt all native32 layers after strict load; five transient slots / six routers."""
import torch
from torch import nn
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel,LlamaPreTrainedModel,create_causal_mask
from .contract import TRACE,ROUTER_INIT_BIAS,OUTPUT_NORM_EPS


def normalize_output(value):
    """Non-affine per-token RMSNorm, entirely FP32; no persistent parameters."""
    value=value.float()
    return value*torch.rsqrt(value.square().mean(-1,keepdim=True)+OUTPUT_NORM_EPS)

class MeshDecoder(LlamaModel):
    def __init__(self,native):
        if transformers_version!='4.54.1' or len(native.layers)!=32 or native.config.num_hidden_layers!=32:
            raise ValueError('requires native32 and transformers4.54.1')
        LlamaPreTrainedModel.__init__(self,native.config)
        self.padding_idx,self.vocab_size=native.padding_idx,native.vocab_size
        self.embed_tokens,self.layers=native.embed_tokens,native.layers
        self.norm,self.rotary_emb=native.norm,native.rotary_emb
        self.gradient_checkpointing=False
        self.routers=nn.ModuleDict()
        with torch.random.fork_rng(devices=[]):
            for name,bias in ROUTER_INIT_BIAS.items():
                router=nn.Linear(native.config.hidden_size,5,bias=True,device='cpu',dtype=torch.float32)
                nn.init.zeros_(router.weight)
                with torch.no_grad():router.bias.copy_(torch.tensor(bias,dtype=torch.float32))
                self.routers[name]=router.to(self.embed_tokens.weight.device)
        self.audit_mode=False
        self.record_real=True
        self.last_audit={}
        self.last_router_stats=None
        self.last_final_read_stats=None
        self.last_layer_trace=()
        self.last_final_norm_calls=0

    @staticmethod
    def write(memory,value,weights):
        return memory+value.unsqueeze(1)*weights.transpose(1,2).unsqueeze(-1)

    @staticmethod
    def read(memory,weights):
        return (memory*weights.transpose(1,2).unsqueeze(-1)).sum(1)

    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=None,**kwargs):
        self.last_router_stats=None;self.last_final_read_stats=None;self.last_audit={}
        if use_cache or self.config.use_cache or past_key_values is not None or self.gradient_checkpointing:
            raise ValueError('MeSH training requires no KV cache or activation checkpointing')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit MeSH audit instead of HF hidden-state collection')
        if (input_ids is None)==(inputs_embeds is None):raise ValueError('exactly one input representation required')
        x=self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if x.dtype!=torch.float32:raise ValueError('MeSH requires FP32 activations')
        if attention_mask is None or attention_mask.shape!=x.shape[:2] or not bool(((attention_mask==0)|(attention_mask==1)).all()) or not bool(attention_mask.bool().any(-1).all()):
            raise ValueError('explicit nonempty binary mask required')
        if cache_position is None:cache_position=torch.arange(x.shape[1],device=x.device)
        if not torch.equal(cache_position,torch.arange(x.shape[1],device=x.device)):
            raise ValueError('full-sequence contiguous positions required')
        if position_ids is None:position_ids=cache_position.unsqueeze(0)
        causal=create_causal_mask(config=self.config,input_embeds=x,attention_mask=attention_mask,
            cache_position=cache_position,past_key_values=None,position_ids=position_ids)
        rope=self.rotary_emb(x,position_ids)
        valid=attention_mask[:,:,None].to(x.dtype)
        h=x*valid
        memory=torch.stack([h,*[torch.zeros_like(h) for _ in range(4)]],dim=1)
        trace=[];stats=[];audit={}
        def capture(name,value):
            if self.audit_mode:audit[name]=value.detach().cpu().clone()
        def route(name,query,value=None):
            logits=self.routers[name](query).float()
            mask=attention_mask.bool() & self.record_real
            if name=='read_final' and hasattr(self,'final_read_output'):
                if value is None:raise ValueError('read_final requires second core OUTPUT')
                normalized=normalize_output(value)
                correction=self.final_read_output(normalized)
                # Diagnostics do not enter autograd or change the normalization
                # domain. Dummy-rank and padding positions are excluded.
                counted=mask[:,:,None]
                self.last_final_read_stats=torch.stack([
                    (logits.detach().double().square()*counted).sum(),
                    (correction.detach().double().square()*counted).sum(),
                    mask.sum().double()*5])
                capture('read_final_output',value)
                capture('read_final_normalized_output',normalized)
                capture('read_final_base_logits',logits)
                capture('read_final_output_logits',correction)
                logits=logits+correction
            weights=torch.softmax(logits,dim=-1)
            selected=weights.detach()*mask[:,:,None]
            entropy=-(weights.detach().clamp_min(1e-30).log()*weights.detach()).sum(-1)
            stats.append(torch.cat([selected.double().sum((0,1)),
                (entropy.double()*mask).sum().reshape(1),mask.sum().double().reshape(1)]))
            capture(name+'_query',query);capture(name+'_weights',weights)
            return weights
        def block(h,i):
            trace.append(i)
            return self.layers[i](h,attention_mask=causal,position_ids=position_ids,past_key_value=None,
                cache_position=cache_position,position_embeddings=rope)*valid
        capture('initial_memory',memory)
        try:
            for i in range(13):h=block(h,i)
            capture('prelude_output',h)
            memory=self.write(memory,h,route('write_pre',h))
            h=self.read(memory,route('read_pre',h))*valid
            capture('memory_pre',memory)
            for loop in range(2):
                entry=h
                capture(f'core{loop}_input',entry)
                for i in range(13,28):h=block(h,i)
                capture(f'core{loop}_output',h)
                memory=self.write(memory,h,route(f'write_{loop}',entry))
                read_name='read_0' if loop==0 else 'read_final'
                h=self.read(memory,route(read_name,entry,h if loop==1 else None))*valid
                capture(f'memory_{loop}',memory)
            capture('coda_input',h)
            for i in range(28,32):h=block(h,i)
            h=self.norm(h)*valid
            self.last_final_norm_calls=1
            self.last_layer_trace=tuple(trace)
            if self.last_layer_trace!=TRACE:raise RuntimeError('MeSH47 trajectory mismatch')
            self.last_router_stats=torch.stack(stats)
            self.last_audit=audit
            return BaseModelOutputWithPast(last_hidden_state=h,past_key_values=None)
        except BaseException:
            self.last_router_stats=None;self.last_final_read_stats=None;self.last_audit={}
            raise

def install(lm):
    if type(lm.model) is not LlamaModel:raise ValueError('refusing to reset an adapted/trained decoder')
    original=dict(lm.model.state_dict());parameters=dict(lm.model.named_parameters())
    mesh=MeshDecoder(lm.model)
    state=mesh.state_dict()
    expected={f'routers.{n}.{side}' for n in ROUTER_INIT_BIAS for side in ('weight','bias')}
    if set(state)-set(original)!=expected or not set(original).issubset(state):
        raise ValueError('unexpected MeSH state inventory')
    if any(not torch.equal(state[n],v) for n,v in original.items()):raise ValueError('inherited values changed')
    current=dict(mesh.named_parameters())
    if any(current[n] is not p for n,p in parameters.items()):raise ValueError('original Parameter objects replaced')
    lm.set_decoder(mesh)
    return mesh


def install_output_projection(core):
    """Only call after strict inheritance of the original six trained routers."""
    if type(core) is not MeshDecoder or hasattr(core,'final_read_output'):
        raise ValueError('refusing to reset or add U to a foreign decoder')
    before=dict(core.state_dict());parameters=dict(core.named_parameters())
    # Linear allocation consumes RNG; restore it so source/model/data RNG do not
    # change merely because the zero-initialized branch has been registered.
    with torch.random.fork_rng(devices=[]):
        projection=nn.Linear(core.config.hidden_size,5,bias=False,device='cpu',dtype=torch.float32)
        nn.init.zeros_(projection.weight)
    core.final_read_output=projection.to(core.embed_tokens.weight.device)
    current=core.state_dict();adopted=dict(core.named_parameters())
    if set(current)-set(before)!={'final_read_output.weight'}:
        raise ValueError('unexpected new final-read tensor inventory')
    # Meta tensors only describe production shapes in local inventory audits;
    # they have no values to compare. Real CPU source transfers check every value.
    if any(not value.is_meta and not torch.equal(current[n],value) for n,value in before.items()):
        raise ValueError('U installation changed inherited values')
    if any(adopted[n] is not p for n,p in parameters.items()):
        raise ValueError('U installation replaced inherited Parameter objects')
    return core.final_read_output
