"""Shared L14..28 delta reentry, raw per-pass exits and no KV reuse."""
import torch
from transformers import __version__ as transformers_version
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.llama.modeling_llama import LlamaModel,LlamaPreTrainedModel,create_causal_mask
from .contract import CORE_START,CORE_END,SCHEDULE
from .adapters import DeltaReentry,install as install_lora,bank_context,BANKS,TARGETS,audit


class RecurrentDecoder(LlamaModel):
    def __init__(self,native):
        if transformers_version!='4.54.1' or len(native.layers)!=32 or native.config.num_hidden_layers!=32:
            raise ValueError('requires original native32 Llama and transformers4.54.1')
        LlamaPreTrainedModel.__init__(self,native.config)
        self.padding_idx,self.vocab_size=native.padding_idx,native.vocab_size
        self.embed_tokens,self.layers=native.embed_tokens,native.layers
        self.norm,self.rotary_emb=native.norm,native.rotary_emb
        self.gradient_checkpointing=False
        install_lora(list(self.layers)[CORE_START:CORE_END])
        self.reentry=DeltaReentry(self.config.hidden_size)
        self.last_adapter_trace,self.last_exit_layer_trace=(),()
        self.last_layer_trace,self.last_gate_trace=(),()
        self.last_final_norm_calls=0

    def _execute(self,x,attention_mask,position_ids=None,cache_position=None,all_exits=False,observer=None):
        if self.gradient_checkpointing or self.config.use_cache or x.dtype!=torch.float32:
            raise ValueError('delta recurrence requires FP32/no-cache/no-activation-checkpointing')
        if (attention_mask is None or attention_mask.shape!=x.shape[:2]
                or not bool(((attention_mask==0)|(attention_mask==1)).all())
                or not bool(attention_mask.bool().any(-1).all())):
            raise ValueError('explicit nonempty binary sequence mask required')
        positions=torch.arange(x.shape[1],device=x.device)
        if cache_position is None:cache_position=positions
        if not torch.equal(cache_position,positions):
            raise ValueError('no-cache full-prefix positions must be contiguous')
        if position_ids is None:position_ids=positions[None,:]
        causal=create_causal_mask(config=self.config,input_embeds=x,attention_mask=attention_mask,
            cache_position=cache_position,past_key_values=None,position_ids=position_ids)
        rope=self.rotary_emb(x,position_ids)
        valid=attention_mask[:,:,None].to(x.dtype)
        trace,adapter_trace=[],[]
        def notify(event,value):
            if observer is not None:observer(event,value)
        def block(h,i,branch,bank=None):
            trace.append((branch,i));adapter_trace.append((i,bank))
            args=dict(attention_mask=causal,position_ids=position_ids,past_key_value=None,
                cache_position=cache_position,position_embeddings=rope)
            if CORE_START<=i<CORE_END:
                with bank_context(self.layers[i],bank):h=self.layers[i](h,**args)
            else:h=self.layers[i](h,**args)
            h=h*valid
            notify('block',(i,bank,branch,h))
            return h
        h=x*valid
        for i in range(CORE_START):h=block(h,i,'front')
        previous_input=h
        notify('initial_input',previous_input)
        anchors=[]
        for t in range(3):
            bank=None if t==0 else BANKS[t-1]
            if bank is not None:
                next_input,parts=self.reentry.enter(previous_input,h,bank,return_parts=True)
                next_input=next_input*valid
                notify('reentry',(t+1,previous_input,h,next_input,parts))
                previous_input=next_input
                h=next_input
            for i in range(CORE_START,CORE_END):h=block(h,i,f'core{t+1}',bank)
            anchors.append(h)
            notify('pass_output',(t+1,h))
        results=[]
        selected=enumerate(anchors) if all_exits else [(2,anchors[2])]
        for t,h in selected:
            for i in range(CORE_END,32):h=block(h,i,f'T{t+1}')
            results.append(self.norm(h)*valid)
        self.last_adapter_trace=tuple(adapter_trace)
        self.last_gate_trace=(2,3)
        self.last_final_norm_calls=3 if all_exits else 1
        self.last_layer_trace=tuple(i for _,i in trace)
        if all_exits:self.last_exit_layer_trace=tuple(trace)
        expected=tuple(range(13))+tuple(range(13,28))*3+tuple(range(28,32))*(3 if all_exits else 1)
        if self.last_layer_trace!=expected or (not all_exits and self.last_layer_trace!=SCHEDULE):
            raise ValueError('wrong70-block three-exit or62-block T3 schedule')
        audit(self)
        return results

    def three_exits(self,inputs_embeds,attention_mask,observer=None):
        return self._execute(inputs_embeds,attention_mask,all_exits=True,observer=observer)

    def forward(self,input_ids=None,attention_mask=None,position_ids=None,past_key_values=None,
            inputs_embeds=None,cache_position=None,use_cache=None,observer=None,**kwargs):
        if use_cache or past_key_values is not None:
            raise ValueError('delta reentry does not reuse KV across layers/passes/forward')
        if kwargs.get('output_attentions') or kwargs.get('output_hidden_states'):
            raise ValueError('use explicit observer for recurrence diagnostics')
        if (input_ids is None)==(inputs_embeds is None):
            raise ValueError('exactly one input representation required')
        x=self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        result=self._execute(x,attention_mask,position_ids,cache_position,observer=observer)
        return BaseModelOutputWithPast(last_hidden_state=result[0],past_key_values=None)


def install(lm):
    if type(lm.model) is not LlamaModel:
        raise ValueError('refusing to reset or adapt an already recurrent decoder')
    original=dict(lm.model.state_dict())
    parameters=dict(lm.model.named_parameters())
    recurrent=RecurrentDecoder(lm.model)
    current=recurrent.state_dict()
    expected={'reentry.projection.weight','reentry.norm.weight',
        'reentry.beta_logits.pass2','reentry.beta_logits.pass3',
        'reentry.step_biases.pass2','reentry.step_biases.pass3'}
    expected.update(f'layers.{i}.{name}.lora_banks.{bank}.{side}' for i in range(13,28)
        for name in TARGETS for bank in BANKS for side in ('A','B'))
    if set(current)-set(original)!=expected or not set(original).issubset(current):
        raise ValueError('unexpected adapter state inventory')
    if any(not torch.equal(current[name],value) for name,value in original.items()):
        raise ValueError('released text values changed during installation')
    actual=dict(recurrent.named_parameters())
    if any(actual[name] is not value for name,value in parameters.items()):
        raise ValueError('original Parameter objects were replaced')
    lm.set_decoder(recurrent)
    return recurrent
