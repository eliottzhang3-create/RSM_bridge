"""Original Qwen3 blocks; both repeats cover the full options-and-answer suffix."""
from dataclasses import dataclass
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model,Qwen3PreTrainedModel
from .adapters import (AdapterConfig,MultiLoRALinear,LORA_TARGETS,HybridAdapters,
                       lora_context,gated_attention)
from .contract import INNER_LAYERS,CORE_START,CORE_END,BLOCK_SCHEDULE,ATTENTION_SCHEDULE


@dataclass(frozen=True)
class PrefixKV:
    layer: int
    end: int
    key: torch.Tensor
    value: torch.Tensor


class CaptureSlot:
    """Exactly one native post-QK-norm/post-RoPE KV update, local to a forward.

    A seed contains only this physical layer's first MAIN prefix. clone keeps
    autograd attached without aliasing the full first-pass storage. No old
    suffix keys, mutable append chains or cross-forward state are accepted.
    """
    def __init__(self,layer,start,width,*,seed=None,capture_end=None):
        if (seed is None) != (start == 0):
            raise ValueError('a suffix attention requires exactly its original prefix')
        if seed is not None and (seed.layer != layer or seed.end != start):
            raise ValueError('prefix belongs to another physical layer or boundary')
        self.layer,self.start,self.width = layer,start,width
        self.seed,self.capture_end = seed,capture_end
        self.calls,self.output_length,self.captured = 0,None,None

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if self.calls or layer_idx != self.layer or key.shape != value.shape:
            raise ValueError('reused/mismatched native KV container')
        if key.shape[-2] != self.width-self.start:
            raise ValueError('query KV length does not cover exactly the new suffix')
        if self.seed is None:
            combined = key,value
        else:
            pk,pv = self.seed.key,self.seed.value
            expected = (*key.shape[:-2],self.start,key.shape[-1])
            if pk.shape != expected or pv.shape != expected or pk.dtype != key.dtype or pk.device != key.device:
                raise ValueError('prefix KV shape/dtype/device differs')
            combined = torch.cat((pk,key),-2),torch.cat((pv,value),-2)
        if self.capture_end is not None:
            if self.start or not 0 < self.capture_end < self.width:
                raise ValueError('only first complete MAIN attention may capture a prefix')
            end = self.capture_end
            self.captured = PrefixKV(self.layer,end,key[:,:,:end].clone(),value[:,:,:end].clone())
        self.calls += 1
        self.output_length = combined[0].shape[-2]
        if self.output_length != self.width:
            raise ValueError('combined KV width differs from the original sequence')
        return combined


def causal_mask(width,start,device,dtype):
    key = torch.arange(width,device=device)
    query = torch.arange(start,width,device=device)
    allowed = key[None,:] <= query[:,None]
    return torch.zeros((1,1,width-start,width),device=device,dtype=dtype).masked_fill(~allowed,float('-inf'))


def rms(x):
    return float(x.detach().float().square().mean().sqrt())


class HybridDecoder(Qwen3Model):
    def __init__(self,native,cfg):
        if transformers_version != '4.57.6' or len(native.layers) != 28:
            raise ValueError('requires complete Eureka Qwen3-28 with transformers4.57.6')
        if any(t != 'full_attention' for t in native.config.layer_types):
            raise ValueError('published Eureka full-attention geometry required')
        Qwen3PreTrainedModel.__init__(self,native.config)
        self.padding_idx,self.vocab_size = native.padding_idx,native.vocab_size
        self.embed_tokens,self.layers = native.embed_tokens,native.layers
        self.norm,self.rotary_emb = native.norm,native.rotary_emb
        self.has_sliding_layers,self.gradient_checkpointing = False,False
        self.config.use_cache = False
        self.adapter_config = cfg
        # Same all-layer, seven-target CPU random draw order as the baseline.
        for layer in self.layers:
            for parent,name in LORA_TARGETS:
                owner = getattr(layer,parent)
                setattr(owner,name,MultiLoRALinear(getattr(owner,name),cfg))
        # New paths and reentry never shift baseline primary A or global RNG.
        with torch.random.fork_rng(devices=[]):
            for i,layer in enumerate(self.layers):
                for parent,name in LORA_TARGETS:
                    wrapper = getattr(getattr(layer,parent),name)
                    if CORE_START <= i < CORE_END:
                        wrapper.add_bank('outer_g2',cfg.outer_rank,cfg.outer_alpha,cfg.outer_dropout)
                    if i in INNER_LAYERS and parent == 'self_attn':
                        wrapper.add_bank('inner',cfg.inner_rank,cfg.inner_alpha,cfg.inner_dropout)
            self.adapters = HybridAdapters(self.config.hidden_size,cfg,self.embed_tokens.weight.device)
        self.collect_diagnostics = False
        self.last_diagnostics,self.last_layer_trace,self.last_attention_trace,self.last_cache_audit = {},(),(),()
        self.last_final_norm_calls = 0

    def forward(self,input_ids=None,inputs_embeds=None,attention_mask=None,position_ids=None,
                cache_position=None,past_key_values=None,use_cache=False,options_start=None,
                answer_start=None,extra_paths=True,observer=None,**kwargs):
        if self.gradient_checkpointing or self.config.use_cache or use_cache or past_key_values is not None:
            raise ValueError('only forward-local differentiable KV is supported; no external cache/recompute')
        if kwargs or (input_ids is None) == (inputs_embeds is None):
            raise ValueError('unsupported arguments or ambiguous input representation')
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch,width,_ = h.shape
        if batch != 1 or width > self.config.max_position_embeddings:
            raise ValueError('fixed native microbatch1 and full context required')
        if attention_mask is None or attention_mask.shape != h.shape[:2] or not bool((attention_mask == 1).all()):
            raise ValueError('one unpadded native sample with explicit 2D mask required')
        if (type(options_start) is not int or type(answer_start) is not int
                or not 0 < options_start < answer_start < width-1 or type(extra_paths) is not bool):
            raise ValueError('invalid options/readout/answer boundaries')
        positions = torch.arange(width,device=h.device)
        if position_ids is not None and not torch.equal(position_ids,positions[None]):
            raise ValueError('nested paths must use original global positions')
        if cache_position is not None and not torch.equal(cache_position,positions):
            raise ValueError('physical positions must be contiguous, without pass offsets')
        rope = self.rotary_emb(h,positions[None])
        masks = {start:causal_mask(width,start,h.device,h.dtype) for start in (0,options_start)}
        trace,attentions,audits,details,outer_prefixes = [],[],[],{},{}
        self.last_diagnostics,self.last_layer_trace,self.last_attention_trace,self.last_cache_audit = {},(),(),()
        self.last_final_norm_calls = 0

        def emit(kind,value):
            if observer is not None:
                observer(kind,value)

        def args(start,slot):
            return dict(attention_mask=masks[start],position_ids=positions[None,start:],
                position_embeddings=tuple(v[:,start:] for v in rope),cache_position=positions[start:],
                past_key_values=slot,use_cache=slot is not None)

        def check_slot(i,phase,start,slot):
            if slot is not None:
                if slot.calls != 1 or slot.output_length != width:
                    raise ValueError('internal KV update count/width differs')
                audits.append((i,phase,start,width))

        def block(i,x,outer=1,start=0):
            layer = self.layers[i]
            bank = 'primary' if outer == 1 else 'outer_g2'
            capture = options_start if extra_paths and i in INNER_LAYERS else (
                options_start if extra_paths and outer == 1 and CORE_START <= i < CORE_END else None)
            slot = (CaptureSlot(i,start,width,seed=outer_prefixes[i] if outer == 2 else None,capture_end=capture)
                    if capture is not None or outer == 2 else None)
            emit('block_input',dict(layer=i,outer=outer,start=start,bank=bank,input=x))
            if extra_paths and i in INNER_LAYERS:
                with lora_context(layer.self_attn,'primary'):
                    main,_ = layer.self_attn(layer.input_layernorm(x),**args(0,slot))
                check_slot(i,'main',0,slot)
                z = x+main
                prefix = slot.captured
                extra_slot = CaptureSlot(i,options_start,width,seed=prefix)
                inner_input = z[:,options_start:]
                with lora_context(layer.self_attn,'inner'):
                    extra,_ = layer.self_attn(layer.input_layernorm(inner_input),**args(options_start,extra_slot))
                check_slot(i,'inner',options_start,extra_slot)
                updated,update = gated_attention(inner_input,extra,self.adapters.inner_gate_logits[str(i)])
                z = torch.cat((z[:,:options_start],updated),dim=1)
                with lora_context(layer.mlp,'primary'):
                    out = z+layer.mlp(layer.post_attention_layernorm(z))
                attentions.extend(((i,1,'main'),(i,1,'inner')))
                emit('inner',dict(layer=i,prefix=prefix,input=x,first=x+main,
                    inner_input=inner_input,extra=extra,update=update,output=out,
                    main_slot=slot,inner_slot=extra_slot,before_ffn=z))
                if self.collect_diagnostics:
                    gate = self.adapters.inner_gate_logits[str(i)].detach().sigmoid()
                    details[str(i+1)] = dict(gate_mean=float(gate.mean()),gate_min=float(gate.min()),
                        gate_max=float(gate.max()),input_rms=rms(inner_input),attention_rms=rms(extra),update_rms=rms(update))
            else:
                with lora_context(layer,bank):
                    out = layer(x,**args(start,slot))
                check_slot(i,'outer' if outer == 2 else 'main',start,slot)
                attentions.append((i,outer,'main'))
                if capture is not None:
                    outer_prefixes[i] = slot.captured
                emit('main',dict(layer=i,outer=outer,start=start,bank=bank,input=x,output=out,slot=slot))
            trace.append((i,outer))
            emit('block',dict(layer=i,outer=outer,start=start,bank=bank,output=out))
            return out

        for i in range(CORE_START):
            h = block(i,h)
        # Both inner attention and outer delta reentry start at the same exact
        # native first-option BPE token. answer_start is supervision metadata;
        # it must never select the outer Prefix KV or the repeated query span.
        u1 = h[:,options_start:]
        for i in range(CORE_START,CORE_END):
            h = block(i,h)
        first_prefix,y1 = h[:,:options_start],h[:,options_start:]
        if extra_paths:
            suffix,parts = self.adapters.enter(u1,y1)
            emit('reentry',dict(u1=u1,y1=y1,u2=suffix,first_prefix=first_prefix,
                                prefixes=outer_prefixes,parts=parts))
            for i in range(CORE_START,CORE_END):
                suffix = block(i,suffix,outer=2,start=options_start)
            h = torch.cat((first_prefix,suffix),dim=1)
            emit('recombined',dict(output=h,first_prefix=first_prefix,suffix=suffix))
        for i in range(CORE_END,28):
            h = block(i,h)
        h = self.norm(h)
        self.last_layer_trace,self.last_attention_trace,self.last_cache_audit = tuple(trace),tuple(attentions),tuple(audits)
        self.last_final_norm_calls = 1
        expected = BLOCK_SCHEDULE if extra_paths else tuple((i,1) for i in range(28))
        expected_attn = ATTENTION_SCHEDULE if extra_paths else tuple((i,1,'main') for i in range(28))
        if self.last_layer_trace != expected or self.last_attention_trace != expected_attn:
            raise ValueError('nested block/attention trajectory differs')
        if self.collect_diagnostics:
            with torch.no_grad():
                self.last_diagnostics = dict(block_calls=len(trace),attention_calls=len(attentions),ffn_calls=len(trace),
                    final_norm_calls=1,options_start=options_start,answer_start=answer_start,
                    outer_start=options_start,outer_suffix_tokens=width-options_start,
                    inner=details,final_suffix_rms=rms(h[:,options_start:]),final_answer_rms=rms(h[:,answer_start:]))
                if extra_paths:
                    beta = parts['beta'].detach()
                    self.last_diagnostics.update(beta_mean=float(beta.mean()),beta_min=float(beta.min()),
                        beta_max=float(beta.max()),delta_rms=rms(parts['delta']),reentry_rms=rms(parts['update']))
        return BaseModelOutputWithPast(last_hidden_state=h,past_key_values=None)


def install(lm,cfg=AdapterConfig()):
    if isinstance(lm.model,HybridDecoder) or any(isinstance(m,MultiLoRALinear) for m in lm.modules()):
        raise ValueError('refusing to reset/reinstall hybrid adapters')
    ids = {id(p) for p in lm.model.parameters()}
    decoder = HybridDecoder(lm.model,cfg)
    if not ids.issubset({id(p) for p in decoder.parameters()}):
        raise ValueError('original Parameter objects were replaced')
    lm.model = decoder
    return decoder
