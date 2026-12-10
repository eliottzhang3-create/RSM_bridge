"""Two sequential nine-layer T2 loops, with separate audio and answer KV scopes."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel, LlamaPreTrainedModel
from .adapters import AdapterConfig, StageAdapters, MultiLoRALinear, LORA_TARGETS, lora_context
from .contract import AUDIO_PREFIX, STAGES, BLOCK_SCHEDULE, MAX_PADDED_TOKENS


class PrefixSlot:
    """Stage/layer-bound single-update cache; no mutable append reuse or detach."""
    def __init__(self, stage, physical, prefix_length, prefix=None):
        self.stage, self.physical, self.prefix_length = stage, physical, prefix_length
        self.prefix, self.calls, self.output_length = prefix, 0, None

    def update(self, key, value, layer_idx, cache_kwargs=None):
        if layer_idx != self.physical or self.calls:
            raise ValueError("unexpected physical layer or reused cache container")
        if key.shape != value.shape:
            raise ValueError("KV shape mismatch")
        self.calls += 1
        if self.prefix is None:
            if key.shape[-2] <= self.prefix_length:
                raise ValueError("first pass must contain both prefix and target")
            self.prefix = (key[:, :, :self.prefix_length].clone(), value[:, :, :self.prefix_length].clone())
            combined = key, value
        else:
            pk, pv = self.prefix
            if pk.shape[-2] != self.prefix_length or pv.shape != pk.shape:
                raise ValueError("only this stage's original prefix may seed the second pass")
            combined = torch.cat((pk,key),dim=-2), torch.cat((pv,value),dim=-2)
        self.output_length = combined[0].shape[-2]
        return combined


def causal_mask(attention, start, length, dtype):
    width = attention.shape[1]
    keys = torch.arange(width, device=attention.device)
    queries = torch.arange(start, start+length, device=attention.device)
    valid = attention.bool()
    qvalid = valid[:, start:start+length]
    allowed = (keys[None,None,:] <= queries[None,:,None]) & valid[:,None,:] & qvalid[:,:,None]
    allowed |= (~qvalid)[:,:,None] & (keys[None,None,:] == queries[None,:,None])
    return torch.zeros((attention.shape[0],1,length,width),device=attention.device,dtype=dtype).masked_fill(
        ~allowed[:,None],float("-inf"))


def masked_rms(x, valid):
    return float(x.detach().float()[valid.bool()].square().mean().sqrt())


class RecurrentDecoder(LlamaModel):
    def __init__(self, native, cfg):
        if transformers_version != "4.54.1" or len(native.layers) != 32:
            raise ValueError("requires native32 Llama and transformers==4.54.1")
        LlamaPreTrainedModel.__init__(self, native.config)
        self.padding_idx, self.vocab_size = native.padding_idx, native.vocab_size
        self.embed_tokens, self.layers = native.embed_tokens, native.layers
        self.norm, self.rotary_emb = native.norm, native.rotary_emb
        self.gradient_checkpointing = False
        self.adapter_config = cfg
        self.adapters = StageAdapters(self.config.hidden_size,cfg)
        for i,layer in enumerate(self.layers):
            for parent,name in LORA_TARGETS:
                owner = getattr(layer,parent)
                setattr(owner,name,MultiLoRALinear(getattr(owner,name),cfg,17 <= i < 28))
        with torch.random.fork_rng(devices=[]):
            for stage,start,end in STAGES:
                for i in range(start,end):
                    for parent,name in LORA_TARGETS:
                        getattr(getattr(self.layers[i],parent),name).add_loop(stage+"_loop",cfg)
        self.collect_diagnostics = False
        self.last_diagnostics, self.last_block_trace, self.last_cache_audit = {}, (), ()
        self.last_final_norm_calls = 0

    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
                inputs_embeds=None,cache_position=None,use_cache=False,options_prefix_length=None,
                observer=None,**kwargs):
        if self.gradient_checkpointing or past_key_values is not None or use_cache:
            raise ValueError("only internal differentiable caches; no cross-forward cache/recomputation")
        if kwargs:
            raise ValueError("unsupported dual-stage argument: "+",".join(sorted(kwargs)))
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("exactly one input representation required")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch,width,_ = hidden.shape
        a,p = AUDIO_PREFIX,options_prefix_length
        if hidden.dtype != torch.float32 or type(p) is not int or not a < p < width or width > MAX_PADDED_TOKENS:
            raise ValueError("invalid FP32 audio/question/options geometry")
        if (attention_mask is None or attention_mask.shape != (batch,width)
                or not bool(((attention_mask == 0) | (attention_mask == 1)).all())):
            raise ValueError("explicit binary three-segment attention mask required")
        valid = attention_mask.bool()
        if (not bool(valid[:,:a].all()) or not bool(valid[:,p-1:p+1].all())
                or bool((valid[:,a:p-1] & ~valid[:,a+1:p]).any())
                or bool((~valid[:,p:-1] & valid[:,p+1:]).any())):
            raise ValueError("fixed audio52/question left-pad/options suffix right-pad required")
        expected_positions = (attention_mask.long().cumsum(-1)-1).clamp_min(0)
        if position_ids is None:
            position_ids = expected_positions
        if not torch.equal(position_ids,expected_positions):
            raise ValueError("both ranges/passes must use original real-token RoPE positions")
        physical_positions = torch.arange(width,device=hidden.device)
        if cache_position is not None and not torch.equal(cache_position,physical_positions):
            raise ValueError("physical positions must be contiguous")
        rope = self.rotary_emb(hidden,position_ids)
        masks = {start:causal_mask(attention_mask,start,width-start,hidden.dtype) for start in (0,a,p)}
        trace,cache_audit,details = [],[],{}

        def block(i,x,bank="primary",start=0,cache=None):
            with lora_context(self.layers[i],bank):
                out = self.layers[i](x,attention_mask=masks[start],position_ids=position_ids[:,start:],
                    past_key_value=cache,use_cache=cache is not None,cache_position=physical_positions[start:],
                    position_embeddings=tuple(v[:,start:] for v in rope))
            out = out*valid[:,start:,None]
            trace.append((i,bank,"options" if start == p else start))
            if cache is not None:
                if cache.calls != 1 or cache.output_length != width:
                    raise ValueError("per-stage KV length/update count differs")
                cache_audit.append((cache.stage,i,bank,start,width))
            if observer is not None:
                observer("block",dict(layer=i,bank=bank,start=start,input=x,output=out,cache=cache))
            return out

        def stage_loop(name,begin,end,h,boundary):
            u1 = h[:,boundary:]
            entry = h
            first_caches = []
            # This first pass sees the complete output of all preceding ranges.
            for i in range(begin,end):
                cache = PrefixSlot(name,i,boundary)
                h = block(i,h,cache=cache)
                first_caches.append(cache)
            prefix_exit,y1 = h[:,:boundary],h[:,boundary:]
            adapter = getattr(self.adapters,name)
            u2,parts = adapter.enter(u1,y1,return_parts=True)
            u2 = u2*valid[:,boundary:,None]
            if observer is not None:
                observer("stage_reentry",dict(stage=name,boundary=boundary,entry=entry,u1=u1,y1=y1,u2=u2,
                    prefix_exit=prefix_exit,parts=parts,first_caches=first_caches))
            suffix = u2
            for i,first in zip(range(begin,end),first_caches):
                cache = PrefixSlot(name,i,boundary,first.prefix)
                suffix = block(i,suffix,name+"_loop",boundary,cache)
            h = torch.cat((prefix_exit,suffix),dim=1)
            if observer is not None:
                observer("stage_exit",dict(stage=name,boundary=boundary,output=h,target=suffix,prefix_exit=prefix_exit))
            if self.collect_diagnostics:
                with torch.no_grad():
                    beta = parts["beta"]
                    weight = adapter.reentry.weight
                    details[name] = dict(prefix_width=boundary,target_width=width-boundary,
                        valid_target_tokens=int(valid[:,boundary:].sum()),
                        beta_logit_min=float(adapter.beta_logits.min()),beta_logit_max=float(adapter.beta_logits.max()),
                        beta_min=float(beta.min()),beta_max=float(beta.max()),beta_mean=float(beta.mean()),
                        initial_input_rms=masked_rms(u1,valid[:,boundary:]),
                        first_output_rms=masked_rms(y1,valid[:,boundary:]),
                        delta_rms=masked_rms(parts["delta"],valid[:,boundary:]),
                        projected_delta_rms=masked_rms(parts["projected"],valid[:,boundary:]),
                        normalized_delta_rms=masked_rms(parts["normalized"],valid[:,boundary:]),
                        gated_update_rms=masked_rms(parts["update"],valid[:,boundary:]),
                        second_input_rms=masked_rms(u2,valid[:,boundary:]),
                        second_output_rms=masked_rms(suffix,valid[:,boundary:]),
                        reentry_distance_from_identity=float((weight-torch.eye(weight.shape[0],device=weight.device)).norm()))
            return h

        hidden = hidden*valid[:,:,None]
        for i in range(9):
            hidden = block(i,hidden)
        hidden = stage_loop("stage1",9,18,hidden,a)
        hidden = block(18,hidden)  # L19 bridges the two independent ranges.
        hidden = stage_loop("stage2",19,28,hidden,p)
        for i in range(28,32):
            hidden = block(i,hidden)
        hidden = self.norm(hidden)*valid[:,:,None]
        self.last_block_trace,self.last_cache_audit = tuple(trace),tuple(cache_audit)
        self.last_final_norm_calls = 1
        if self.last_block_trace != BLOCK_SCHEDULE:
            raise ValueError("sequential dual-stage trajectory differs")
        self.last_diagnostics = {}
        if self.collect_diagnostics:
            self.last_diagnostics = dict(block_calls=50,attention_calls=50,ffn_calls=50,final_norm_calls=1,
                sequence_width=width,options_prefix_width=p,stage1_prefix_cache_layers=9,stage2_prefix_cache_layers=9,
                stages=details,statistics="rank0_last_micro_valid_target_tokens_only",
                output="each_stage_first_prefix_plus_second_target")
        return BaseModelOutputWithPast(last_hidden_state=hidden,past_key_values=None)


def install(lm,cfg=AdapterConfig()):
    if isinstance(lm.model,RecurrentDecoder):
        raise ValueError("refusing to reinstall/reset adapters")
    original = {id(p) for p in lm.model.parameters()}
    decoder = RecurrentDecoder(lm.model,cfg).to(device=lm.model.embed_tokens.weight.device,dtype=torch.float32)
    if not original.issubset({id(p) for p in decoder.parameters()}):
        raise ValueError("original Parameter objects were replaced")
    lm.set_decoder(decoder)
    return decoder
