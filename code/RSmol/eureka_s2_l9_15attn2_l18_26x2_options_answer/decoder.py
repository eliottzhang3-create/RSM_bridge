"""Native Qwen3 L9-22 x3; only first-pass Audio KV is read-only reused."""
from dataclasses import dataclass
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model,Qwen3PreTrainedModel
from .adapters import AdapterConfig,MultiLoRALinear,LORA_TARGETS,HybridAdapters,lora_context
from .contract import CORE_START,CORE_END,BLOCK_SCHEDULE,INFERENCE_SCHEDULE


@dataclass(frozen=True)
class AudioKV:
    layer: int
    positions: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor


class AudioSlot:
    """One native update; scatter Audio and nonaudio KV into original order.

    Audio is an interior span. Never freeze the preceding template, audio
    boundary markers, Question or Options as a contiguous prefix. All tensors
    are local to this forward; clone preserves the autograd graph.
    """
    def __init__(self,layer,width,audio_positions,queries,seed=None,capture=False):
        self.layer,self.width = layer,width
        self.positions,self.queries = audio_positions,queries
        self.seed,self.capture = seed,capture
        self.calls,self.captured = 0,None
        full = torch.arange(width,device=queries.device)
        if (queries.ndim != 1 or audio_positions.ndim != 1 or not audio_positions.numel()
                or not torch.equal(audio_positions,audio_positions.unique(sorted=True))
                or not bool(((audio_positions >= 0)&(audio_positions < width)).all())):
            raise ValueError('invalid Audio position inventory')
        if seed is None:
            if not capture or not torch.equal(queries,full):
                raise ValueError('first full MAIN must capture its Audio KV')
        elif (capture or seed.layer != layer or not torch.equal(seed.positions,audio_positions)
                or not torch.equal(torch.cat((queries,audio_positions)).sort().values,full)):
            raise ValueError('wrong physical layer/Audio boundary or duplicate/missing query positions')

    def update(self,key,value,layer_idx,cache_kwargs=None):
        if (self.calls or layer_idx != self.layer or key.shape != value.shape
                or key.shape[-2] != self.queries.numel()):
            raise ValueError('reused/mismatched Audio KV container')
        self.calls += 1
        if self.seed is None:
            self.captured = AudioKV(self.layer,self.positions.clone(),
                key.index_select(-2,self.positions).clone(),value.index_select(-2,self.positions).clone())
            return key,value
        result = []
        for old,new in ((self.seed.key,key),(self.seed.value,value)):
            if (old.shape != (*new.shape[:-2],self.positions.numel(),new.shape[-1])
                    or old.dtype != new.dtype or old.device != new.device):
                raise ValueError('Audio KV shape/dtype/device differs')
            out = new.new_zeros((*new.shape[:-2],self.width,new.shape[-1]))
            result.append(out.index_copy(-2,self.positions,old).index_copy(-2,self.queries,new))
        return tuple(result)


def causal_mask(width,queries,device,dtype):
    if isinstance(queries,int):queries = torch.arange(queries,width,device=device)
    allowed = torch.arange(width,device=device)[None,:] <= queries[:,None]
    return torch.zeros((1,1,len(queries),width),device=device,dtype=dtype).masked_fill(~allowed,float('-inf'))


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
        for layer in self.layers:
            for parent,name in LORA_TARGETS:
                owner = getattr(layer,parent)
                setattr(owner,name,MultiLoRALinear(getattr(owner,name),cfg))
        with torch.random.fork_rng(devices=[]):
            for layer in self.layers[CORE_START:CORE_END]:
                for parent,name in LORA_TARGETS:
                    wrapper = getattr(getattr(layer,parent),name)
                    for bank in ('pass2','pass3'):
                        wrapper.add_bank(bank,cfg.outer_rank,cfg.outer_alpha,cfg.outer_dropout)
            self.adapters = HybridAdapters(self.config.hidden_size,cfg,self.embed_tokens.weight.device)
        self.collect_diagnostics = False
        self.last_diagnostics,self.last_layer_trace,self.last_adapter_trace = {},(),()
        self.last_cache_audit,self.last_final_norm_calls = (),0

    def _execute(self,h,attention_mask,audio_mask,*,all_exits=False,extra_paths=True,observer=None):
        if self.gradient_checkpointing or self.config.use_cache:
            raise ValueError('no external cache or activation recomputation supported')
        if (h.ndim != 3 or h.shape[0] != 1 or h.shape[1] > self.config.max_position_embeddings
                or attention_mask is None or attention_mask.shape != h.shape[:2]
                or not bool((attention_mask == 1).all()) or audio_mask is None
                or audio_mask.shape != h.shape[:2] or audio_mask.dtype != torch.bool):
            raise ValueError('one full unpadded native sample with explicit Audio mask required')
        width = h.shape[1]
        positions = torch.arange(width,device=h.device)
        audio = positions[audio_mask[0]]
        text = positions[~audio_mask[0]]
        if not len(audio) or not len(text) or not torch.equal(audio,torch.arange(audio[0],audio[-1]+1,device=h.device)):
            raise ValueError('exactly one nonempty native Audio span and nonaudio positions required')
        rope = self.rotary_emb(h,positions[None])
        masks = {False:causal_mask(width,positions,h.device,h.dtype),True:causal_mask(width,text,h.device,h.dtype)}
        traces,banks,audits,seeds = [],[],[],{}
        self.last_diagnostics,self.last_layer_trace,self.last_adapter_trace = {},(),()
        self.last_cache_audit,self.last_final_norm_calls = (),0

        def emit(event,value):
            if observer is not None:observer(event,value)

        def block(i,x,t=1,coda=False):
            repeated = t > 1 and not coda
            query = text if repeated else positions
            bank = f'pass{t}' if repeated else 'primary'
            in_core = CORE_START <= i < CORE_END
            slot = (AudioSlot(i,width,audio,query,seed=seeds.get(i) if repeated else None,capture=not repeated)
                    if in_core and extra_paths else None)
            with lora_context(self.layers[i],bank):
                out = self.layers[i](x,attention_mask=masks[repeated],position_ids=query[None],
                    position_embeddings=tuple(v.index_select(1,query) for v in rope),
                    cache_position=query,past_key_values=slot,use_cache=slot is not None)
            if slot is not None:
                if slot.calls != 1:raise ValueError('native Attention failed to update exactly one KV slot')
                if not repeated:seeds[i] = slot.captured
                audits.append((i,t,len(query),len(audio),width))
            traces.append((i,t));banks.append((i,t,bank))
            emit('block',dict(layer=i,pass_index=t,coda=coda,queries=query,bank=bank,
                              input=x,output=out,slot=slot))
            return out

        for i in range(CORE_START):h = block(i,h)
        previous_input = h.index_select(1,text)
        for i in range(CORE_START,CORE_END):h = block(i,h)
        first_audio = h.index_select(1,audio)
        anchors = [h]
        if extra_paths:
            for t in (2,3):
                current,parts = self.adapters.enter(previous_input,h.index_select(1,text),f'pass{t}')
                emit('reentry',dict(pass_index=t,u=previous_input,y=h.index_select(1,text),
                                    output=current,parts=parts,seeds=seeds,queries=text))
                previous_input = current
                for i in range(CORE_START,CORE_END):current = block(i,current,t)
                h = h.new_zeros(h.shape).index_copy(1,audio,first_audio).index_copy(1,text,current)
                anchors.append(h)
                emit('anchor',dict(pass_index=t,output=h,audio=first_audio,text=current))
        selected = list(enumerate(anchors,1)) if all_exits else [(len(anchors),anchors[-1])]
        results = []
        for t,h in selected:
            for i in range(CORE_END,28):h = block(i,h,t,coda=True)
            results.append(self.norm(h))
        self.last_layer_trace,self.last_adapter_trace,self.last_cache_audit = tuple(traces),tuple(banks),tuple(audits)
        self.last_final_norm_calls = len(results)
        if all_exits and extra_paths and self.last_layer_trace != BLOCK_SCHEDULE:
            raise ValueError('three-exit 68-block trajectory differs')
        if not all_exits and extra_paths and tuple(i for i,t in traces) != INFERENCE_SCHEDULE:
            raise ValueError('T3 56-block trajectory differs')
        if self.collect_diagnostics:
            self.last_diagnostics = dict(block_calls=len(traces),attention_calls=len(traces),ffn_calls=len(traces),
                final_norm_calls=len(results),audio_tokens=len(audio),updated_nonaudio_tokens=len(text),
                gate2_mean=float(self.adapters.beta_logits['pass2'].detach().sigmoid().mean()),
                gate3_mean=float(self.adapters.beta_logits['pass3'].detach().sigmoid().mean()))
        return results

    def three_exits(self,inputs_embeds,attention_mask,audio_mask,observer=None):
        return self._execute(inputs_embeds,attention_mask,audio_mask,all_exits=True,observer=observer)

    def forward(self,input_ids=None,inputs_embeds=None,attention_mask=None,audio_mask=None,
                position_ids=None,cache_position=None,past_key_values=None,use_cache=False,
                extra_paths=True,observer=None,**kwargs):
        if use_cache or past_key_values is not None or kwargs or (input_ids is None) == (inputs_embeds is None):
            raise ValueError('only forward-local Audio KV and one input representation supported')
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        positions = torch.arange(h.shape[1],device=h.device)
        if ((position_ids is not None and not torch.equal(position_ids,positions[None]))
                or (cache_position is not None and not torch.equal(cache_position,positions))):
            raise ValueError('all passes must retain original global positions')
        result = self._execute(h,attention_mask,audio_mask,extra_paths=extra_paths,observer=observer)
        return BaseModelOutputWithPast(last_hidden_state=result[-1],past_key_values=None)


def install(lm,cfg=AdapterConfig()):
    if isinstance(lm.model,HybridDecoder) or any(isinstance(m,MultiLoRALinear) for m in lm.modules()):
        raise ValueError('refusing to reinstall/reset trained adapters')
    original = {id(p) for p in lm.model.parameters()}
    lm.model = HybridDecoder(lm.model,cfg)
    if not original.issubset({id(p) for p in lm.model.parameters()}):
        raise ValueError('original Parameter objects replaced')
    return lm.model
