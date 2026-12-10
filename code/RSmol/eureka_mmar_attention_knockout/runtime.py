"""Reversible all-head edge knockout on original BF16 Qwen3; native audio once."""
from contextlib import contextmanager
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
from eureka_audio import common,runtime as native
from samsone_stage1.runtime import tensor_fingerprint
from . import config,spans


def state_digest(model): return common.sha({n:tensor_fingerprint(v) for n,v in model.state_dict().items()})


def construct(a,device='cpu'):
    from transformers import __version__
    if __version__!='4.57.6': raise ValueError('existing Eureka transformers==4.57.6 required')
    from .audio import Inputs
    instance,audit=native.construct(a,device=device)
    instance['inputs']=Inputs(instance['inputs'].processor,a.model_dir)
    instance['model'].requires_grad_(False)
    rt=Runtime(instance)
    cfg=rt.lm.config
    if (cfg.hidden_size,cfg.intermediate_size,cfg.num_attention_heads,cfg.num_key_value_heads,cfg.head_dim,cfg.vocab_size)!=(2048,6144,16,8,128,151936):
        raise ValueError('published Eureka Qwen3 geometry required')
    audit.update(text_config=cfg.to_dict(),state_sha256=state_digest(rt.model),readout='last_native_prompt_query_no_cache')
    return rt,audit


def masks(length,record,path,device):
    if length!=record['readout']+1 or not record['option_union']: raise ValueError('invalid readout/options')
    audio=record['audio_positions'];options=record['option_union']
    if (not audio or len(set(audio))!=len(audio) or len(set(options))!=len(options)
            or not 0<=min(audio)<=max(audio)<min(options)<=max(options)<record['readout']):
        raise ValueError('invalid audio/option/readout ordering')
    base=torch.zeros((1,1,length,length),device=device,dtype=torch.bfloat16)
    base.masked_fill_(~torch.ones((length,length),device=device,dtype=torch.bool).tril(),float('-inf'))
    blocked=base.clone()
    if path=='audio_to_options': queries,keys=options,audio
    elif path=='options_to_answer': queries,keys=[record['readout']],options
    elif path=='reverse_null': queries,keys=audio,options
    elif path=='baseline': queries,keys=[],[]
    else: raise ValueError('unregistered edge path')
    if queries:
        q=torch.tensor(queries,device=device);k=torch.tensor(keys,device=device)
        blocked[0,0,q[:,None],k[None,:]]=float('-inf')
    removed=int((base.isfinite()&~blocked.isfinite()).sum())
    if not bool(blocked.isfinite().any(-1).all()): raise ValueError('fully blocked query prohibited')
    return base.contiguous(),blocked.contiguous(),removed


class PrefixCaptured(Exception): pass


class Runtime:
    def __init__(self,instance):
        self.instance=instance;self.model=instance['model'];self.lm=self.model.backbone
        self.builder=instance['inputs'];self.device=instance['device'];self.active=False
        if type(self.lm.model) is not Qwen3Model or len(self.lm.model.layers)!=28:
            raise ValueError('original single-pass Qwen3-28 required')
        if (any(m.training for m in self.model.modules()) or any(p.requires_grad or p.dtype!=torch.bfloat16 for p in self.model.parameters())
                or any(k!='full_attention' for k in self.lm.config.layer_types)):
            raise ValueError('original frozen BF16 full-attention model required')
        self.parameter_ids={n:id(p) for n,p in self.model.named_parameters()}
        self.tie=self.model.get_input_embeddings().weight is self.model.get_output_embeddings().weight
        if not self.tie: raise ValueError('original embedding/head tie required')

    def verify_parameters(self):
        if (self.parameter_ids!={n:id(p) for n,p in self.model.named_parameters()}
                or self.model.get_input_embeddings().weight is not self.model.get_output_embeddings().weight):
            raise ValueError('original parameters or embedding/head tie changed')

    def prefix(self,record):
        prepared,detail=self.builder.prepare(record['audio']['path'],record['prompt'])
        expanded=spans.expand(record,detail['audio_tokens']);ids=prepared['input_ids'];types=prepared['token_type_ids']
        first,last=record['template_parts_ids'];n=detail['audio_tokens']
        expected=first+[common.TOKENS['<|audio_start|>']]+[common.TOKENS['<|audio_pad|>']]*n+[
            common.TOKENS['<|audio_end|>']]+last
        if (ids[0].tolist()!=expected or (types[0]==3).nonzero().flatten().tolist()!=expanded['audio_positions']
                or ids.shape[1]>self.lm.config.max_position_embeddings):
            raise ValueError('native expanded input differs or exceeds context; no truncation')
        captured={};counts=[0,0]
        def capture(_m,args,kwargs):
            captured['prefix']=kwargs['inputs_embeds'].detach().clone()
            raise PrefixCaptured()
        handles=[self.lm.register_forward_pre_hook(capture,with_kwargs=True),
            self.model.audio_encoder.register_forward_hook(lambda *_:counts.__setitem__(0,counts[0]+1)),
            self.model.audio_moe_adaptor.register_forward_hook(lambda *_:counts.__setitem__(1,counts[1]+1))]
        mask=torch.ones_like(ids,device=self.device)
        try:
            with torch.inference_mode(),native.autocast(self.device):
                try:
                    self.model(input_ids=ids.to(self.device),token_type_ids=types.to(self.device),attention_mask=mask,
                        mel_batch_list=prepared['mels'].to(device=self.device,dtype=torch.bfloat16),use_cache=False)
                except PrefixCaptured: pass
        finally:
            for handle in handles: handle.remove()
        prefix=captured.get('prefix')
        if (prefix is None or prefix.shape!=(1,len(expected),self.lm.config.hidden_size) or counts!=[1,1]
                or prefix.dtype!=torch.bfloat16 or not bool(prefix.isfinite().all())):
            raise ValueError('invalid native prefix/audio call count')
        text=(types[0]!=3).nonzero().flatten().to(self.device)
        with torch.inference_mode(): embeddings=self.lm.get_input_embeddings()(ids.to(self.device)[:,text])
        if not torch.equal(prefix[:,text],embeddings): raise ValueError('native text embeddings changed')
        return dict(prefix=prefix,mask=mask,record=expanded,detail=detail)

    @contextmanager
    def route(self,base,blocked,layers,observe=True):
        if self.active or len(layers)!=len(set(layers)) or any(type(i) is not int or not 1<=i<=28 for i in layers):
            raise ValueError('invalid or nested attention intervention')
        self.verify_parameters();self.active=True;handles=[];trace=[];selected=set(layers)
        def before(i):
            def hook(_m,args,kwargs):
                kwargs=dict(kwargs);kwargs['attention_mask']=blocked if i in selected else base
                if observe: trace.append(i)
                return args,kwargs
            return hook
        try:
            for i,layer in enumerate(self.lm.model.layers,1):
                handles.append(layer.self_attn.register_forward_pre_hook(before(i),with_kwargs=True))
            yield trace
        finally:
            for handle in handles: handle.remove()
            self.active=False;self.verify_parameters()

    def forward(self,value,record,condition,observe=True):
        r=value['record'];prefix=value['prefix']
        base,blocked,removed=masks(prefix.shape[1],r,condition['path'],self.device)
        with self.route(base,blocked,condition['layers'],observe) as trace,torch.inference_mode(),native.autocast(self.device):
            out=self.lm.model(inputs_embeds=prefix,attention_mask=base,position_ids=torch.arange(prefix.shape[1],device=self.device)[None],
                              use_cache=False,output_hidden_states=False,return_dict=True)
            logits=self.lm.lm_head(out.last_hidden_state[:,-1])[0].float()
        if (observe and trace!=list(range(1,29))) or out.past_key_values is not None or logits.shape!=(self.lm.config.vocab_size,) or not bool(logits.isfinite().all()):
            raise ValueError('invalid Qwen3 trajectory or formal logits')
        return logits,dict(removed_edges_per_head_per_layer=removed if condition['layers'] else 0,
            selected_layers=condition['layers'],query_heads=self.lm.config.num_attention_heads,
            audio_tokens=r['audio_tokens'],sequence_length=prefix.shape[1],readout=r['readout'])

    def controls(self,value,record):
        before=state_digest(self.model);condition=config.conditions()[0]
        baseline,_=self.forward(value,record,condition);repeat,_=self.forward(value,record,condition)
        unobserved,_=self.forward(value,record,condition,observe=False)
        diagnostic=dict(numeric_control_policy='diagnostic_only_no_thresholds',native_reference_status='RECORDED',
                        native_max_abs_error=None,native_top1_equal=None)
        try:
            with torch.inference_mode(),native.autocast(self.device):
                output=self.lm.model(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False,return_dict=True)
                reference=self.lm.lm_head(output.last_hidden_state[:,-1])[0].float()
            finite=bool(reference.isfinite().all())
            diagnostic.update(native_finite=finite,native_logits_exact=torch.equal(reference,baseline),
                native_max_abs_error=float((reference-baseline).abs().max()) if finite else None,
                native_top1_equal=bool(reference.argmax()==baseline.argmax()) if finite else None)
        except RuntimeError as exc: diagnostic.update(native_reference_status='ERROR_RECORDED',native_reference_error=repr(exc))
        null,_=self.forward(value,record,dict(condition,path='reverse_null',layers=list(range(1,29))))
        late,_=self.forward(value,record,dict(condition,path='audio_to_options',layers=[28]))
        self.forward(value,record,config.conditions()[1]);restored,_=self.forward(value,record,condition)
        if before!=state_digest(self.model): raise ValueError('attention intervention mutated original state')
        return dict(status='PASS',**diagnostic,repeat_exact=torch.equal(baseline,repeat),
            observer_exact=torch.equal(baseline,unobserved),reverse_null_exact=torch.equal(baseline,null),
            last28_audio_options_exact=torch.equal(baseline,late),restored_exact=torch.equal(baseline,restored),state_unchanged=True)
