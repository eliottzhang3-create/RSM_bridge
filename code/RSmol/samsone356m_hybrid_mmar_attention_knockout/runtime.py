"""Training no-cache forward, grouped block selection, actual suffix mask slices."""
import copy
from contextlib import contextmanager
from samsone_stage1 import common
from samsone356m_attention_knockout.runtime import masks,state_digest,Runtime as FullRuntime
from . import config


def construct(a,device='cpu'):
    from samsone356m_hybrid_attn2_eval.runtime import construct as restored
    args=copy.copy(a);args.model='hybrid_attn2'
    instance,audit=restored(args,device=device,dtype='float32')
    engine=Runtime(instance)
    audit.update(text_config=engine.lm.config.to_dict(),state_sha256=state_digest(instance.model),
        attention_backend='sdpa',readout='native_post_colon_space_no_external_cache',
        grouped_logical_schedule=[list(v) for v in config.BLOCKS],attention_calls=69)
    return engine,audit


class Runtime(FullRuntime):
    def __init__(self,instance):
        import torch
        from samsone356m_s2_l18_28x2_hybrid_attn2.recurrent import RecurrentDecoder
        from samsone356m_s2_l18_28x2_hybrid_attn2.adapters import MultiLoRALinear
        self.instance=instance;self.lm=instance.model.text_model.model;self.device=instance.device
        decoder=self.lm.model
        if (not hasattr(decoder,'adapters') or len(decoder.layers)!=32
                or len(decoder.adapters.inner_gate_logits)!=26):raise ValueError('schema10 hybrid69/43 decoder required')
        self.lm.set_attn_implementation('sdpa')
        # No second full model allocation: this view shares original restored modules.
        self.reference=copy.copy(decoder);self.reference.__class__=RecurrentDecoder
        self.reference.config=copy.deepcopy(decoder.config);self.reference.config.use_cache=False
        self.reference.collect_diagnostics=False
        if (any(m.training for m in instance.model.modules())
                or any(p.dtype!=torch.float32 or p.requires_grad for p in instance.model.parameters())
                or any(m.active_bank!='primary' for m in decoder.modules() if isinstance(m,MultiLoRALinear))):
            raise ValueError('frozen eval FP32 original exclusive banks required')
        self.parameter_ids={n:id(p) for n,p in instance.model.named_parameters()};self.active=False

    def prefix(self,record):
        value=super().prefix(record)
        from samsone356m_hybrid_attn2_eval.split import describe
        split=describe(self.instance,record['prompt'])
        if (split['prompt_token_ids']!=record['prompt_ids'] or split['answer_prefix_length']!=record['answer_prefix_length']
                or split['answer_prefix_length']!=record['readout']):
            raise ValueError('original complete-prompt final-colon/space boundary differs')
        value['answer_prefix_length']=split['answer_prefix_length']
        return value

    @contextmanager
    def route(self,base,blocked,condition,record,observe=True):
        import torch
        if self.active:raise ValueError('nested intervention')
        selected=set(condition['layers'])
        if len(selected)!=len(condition['layers']) or any(type(i) is not int or not 1<=i<=43 for i in selected):
            raise ValueError('logical block selection differs')
        self.verify_parameters();self.active=True;handles=[];trace=[];ffns=[];reentries=[];norms=[];counter=[0]
        width=record['readout']+1;p=record['answer_prefix_length']
        def before(physical):
            def hook(module,args,kwargs):
                ordinal=counter[0]
                if ordinal>=69:raise ValueError('extra attention call')
                logical,wanted,g,r=config.ATTENTIONS[ordinal];counter[0]+=1
                meta=config.call_metadata(logical,wanted,g,r)
                if physical!=wanted or module.q_proj.active_bank!=meta['bank']:
                    raise ValueError('actual physical/outer/inner bank trajectory differs')
                start=(0 if g==1 else 52) if r==1 else (p if physical in config.LATE else 52)
                x=args[0] if args else kwargs['hidden_states']
                positions=kwargs.get('position_ids');cache_positions=kwargs.get('cache_position')
                if (x.shape[1]!=width-start or not torch.equal(positions,torch.arange(start,width,device=x.device)[None])
                        or not torch.equal(cache_positions,torch.arange(start,width,device=x.device))
                        or kwargs['attention_mask'].shape!=(1,1,width-start,width)):
                    raise ValueError('native suffix query/position/mask geometry differs')
                kw=dict(kwargs);kw['attention_mask']=(blocked if logical in selected else base)[:,:,start:,:].contiguous()
                trace.append(dict(**meta,query_start=start,selected=logical in selected))
                return args,kw
            return hook
        def ffn(physical):
            def hook(module,args):
                index=len(ffns)
                if (index>=43 or config.BLOCKS[index][0]!=physical
                        or module.gate_proj.active_bank!=('primary' if config.BLOCKS[index][1]==1 else 'outer_g2')):
                    raise ValueError('FFN physical/pass bank trajectory differs')
                ffns.append(physical)
            return hook
        try:
            for i,layer in enumerate(self.reference.layers,1):
                handles.append(layer.self_attn.register_forward_pre_hook(before(i),with_kwargs=True))
                handles.append(layer.mlp.register_forward_pre_hook(ffn(i)))
            handles.append(self.reference.adapters.reentry.register_forward_pre_hook(lambda *_:reentries.append(len(ffns))))
            handles.append(self.reference.norm.register_forward_pre_hook(lambda *_:norms.append(len(ffns))))
            yield trace
            if counter[0]!=69 or len(ffns)!=43 or reentries!=[28] or norms!=[43]:
                raise ValueError('69 attention/43 FFN/one reentry/one norm required')
        finally:
            for handle in handles:handle.remove()
            self.active=False;self.verify_parameters()

    def forward(self,value,record,condition,observe=True):
        import torch
        length=value['prefix'].shape[1]
        base,blocked,_=masks(length,record,condition['path'],self.device)
        with self.route(base,blocked,condition,record,observe),torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            out=self.reference(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False,
                position_ids=torch.arange(length,device=self.device)[None],answer_prefix_length=value['answer_prefix_length'])
            logits=self.lm.lm_head(out.last_hidden_state[:,-1])[0]
        if logits.dtype!=torch.float32 or out.past_key_values is not None or not bool(torch.isfinite(logits).all()):
            raise ValueError('invalid FP32 final logits or external cache')
        return logits,config.expected_mask_audit(record,condition)

    def controls(self,value,record):
        import torch
        before=state_digest(self.instance.model)
        baseline=dict(id='baseline',path='baseline',layers=[])
        clean,_=self.forward(value,record,baseline);repeat,_=self.forward(value,record,baseline)
        unobserved,_=self.forward(value,record,baseline,observe=False)
        with torch.inference_mode():
            native=self.lm.lm_head(self.reference(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False,
                answer_prefix_length=record['answer_prefix_length']).last_hidden_state[:,-1])[0]
        null,_=self.forward(value,record,dict(baseline,path='reverse_null',layers=list(range(1,44))))
        late,_=self.forward(value,record,dict(baseline,path='audio_to_options',layers=[43]))
        _,audit=self.forward(value,record,dict(baseline,path='options_to_answer',layers=[28,29]))
        restored,_=self.forward(value,record,baseline)
        if before!=state_digest(self.instance.model):raise ValueError('intervention mutated complete model state')
        ids=[i for i in record['candidate_token_ids'] if i is not None]
        def diagnostic(z):return dict(finite=bool(torch.isfinite(z).all()),exact=bool(torch.equal(clean,z)),
            max_abs_error=float((clean-z).abs().max()),full_top1_equal=bool(torch.equal(clean.argmax(),z.argmax())),
            label_top1_equal=bool(torch.equal(clean[ids].argmax(),z[ids].argmax())))
        return dict(status='PASS',numeric_control_policy='diagnostic_only_no_thresholds',native_reference_status='RECORDED',
            native_max_abs_error=float((clean-native).abs().max()),native_top1_equal=bool(torch.equal(clean.argmax(),native.argmax())),
            diagnostics={name:diagnostic(z) for name,z in (('native_training_2d',native),('repeat',repeat),
                ('unobserved',unobserved),('reverse_null',null),('last43_audio_options',late),('restored',restored))},
            active_window_audit=audit,state_unchanged=True)
