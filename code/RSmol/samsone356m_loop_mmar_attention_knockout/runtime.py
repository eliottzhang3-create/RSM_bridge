"""Original trained no-cache decoder; hooks select execution ordinals, never shared modules as a group."""
import copy
from contextlib import contextmanager
from samsone_stage1 import common
from samsone356m_attention_knockout.runtime import masks,state_digest,Runtime as FullRuntime
from . import config


def construct(a,device='cpu'):
    from samsone356m_s2_concat_gate_eval.runtime import construct as restored
    args=copy.copy(a);args.model='l14_25x3_concat_gate'
    instance,audit=restored(args,device=device,dtype='float32')
    engine=Runtime(instance)
    audit.update(text_config=engine.lm.config.to_dict(),state_sha256=state_digest(instance.model),
        attention_backend='sdpa',readout='last_prompt_query_no_cache',logical_schedule=list(config.SCHEDULE))
    return engine,audit


class Runtime(FullRuntime):
    # Prefix capture and parameter checks are copied through the unchanged parent
    # public frontend helpers; no generation or tokenized answer is evaluated.
    def __init__(self,instance):
        import torch
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
        self.instance=instance;self.lm=instance.model.text_model.model;self.device=instance.device
        decoder=self.lm.model
        if not isinstance(decoder,RecurrentDecoder) or len(decoder.layers)!=32 or not hasattr(decoder,'shared_gate'):
            raise ValueError('trained32/shared-gate 56-call architecture required')
        self.lm.set_attn_implementation('sdpa')
        # Strict loader installs the cache wrapper. Share its immutable modules
        # with the actual original training no-cache forward; never duplicate GPU weights.
        self.reference=copy.copy(decoder);self.reference.__class__=RecurrentDecoder
        self.reference.config=copy.deepcopy(decoder.config);self.reference.config.use_cache=False
        if any(m.training for m in instance.model.modules()) or any(p.dtype!=torch.float32 or p.requires_grad for p in instance.model.parameters()):
            raise ValueError('eval/frozen FP32 model required')
        self.parameter_ids={n:id(p) for n,p in instance.model.named_parameters()};self.active=False

    @contextmanager
    def route(self,base,blocked,layers,observe=True):
        if self.active:raise ValueError('nested intervention')
        if len(layers)!=len(set(layers)) or any(type(i) is not int or not 1<=i<=56 for i in layers):
            raise ValueError('invalid logical layer selection')
        self.verify_parameters();self.active=True;handles=[];trace=[];gates=[];norms=[];counter=[0]
        selected=set(layers)
        def before(physical):
            def hook(_m,args,kwargs):
                counter[0]+=1;logical=counter[0]
                if logical>56 or config.SCHEDULE[logical-1]!=physical:raise ValueError('logical/physical attention order differs')
                kw=dict(kwargs);kw['attention_mask']=blocked if logical in selected else base
                trace.append(dict(logical=logical,physical=physical,blocked=logical in selected))
                return args,kw
            return hook
        try:
            for i,layer in enumerate(self.reference.layers,1):
                handles.append(layer.self_attn.register_forward_pre_hook(before(i),with_kwargs=True))
            handles.append(self.reference.shared_gate.register_forward_pre_hook(lambda *_:gates.append(counter[0])))
            handles.append(self.reference.norm.register_forward_pre_hook(lambda *_:norms.append(counter[0])))
            yield trace
            if (counter[0]!=56 or gates!=list(config.GATES) or norms!=[56]
                    or [r['logical'] for r in trace if r['blocked']]!=sorted(layers)):
                raise ValueError('56 attention/three gate/one norm/selected-call contract differs')
        finally:
            for h in handles:h.remove()
            self.active=False;self.verify_parameters()

    def forward(self,value,record,condition,observe=True):
        import torch
        base,blocked,removed=masks(value['prefix'].shape[1],record,condition['path'],self.device)
        with self.route(base,blocked,condition['layers'],observe) as trace,torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            out=self.reference(inputs_embeds=value['prefix'],attention_mask=base,use_cache=False,
                position_ids=torch.arange(base.shape[-1],device=self.device)[None,:])
            logits=self.lm.lm_head(out.last_hidden_state[:,-1])[0]
        if logits.dtype!=torch.float32 or not bool(torch.isfinite(logits).all()):raise ValueError('invalid FP32 final logits')
        return logits,dict(removed_edges_per_head_per_layer=removed if condition['layers'] else 0,
            selected_layers=condition['layers'],query_heads=15,logical_calls=56,gate_after=list(config.GATES),
            final_norm_calls=1,masked_calls=[r for r in trace if r['blocked']])

    def controls(self,value,record):
        import torch
        before=state_digest(self.instance.model);baseline=config.conditions()[0]
        clean,_=self.forward(value,record,baseline);repeat,_=self.forward(value,record,baseline)
        original_kwargs=dict(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False)
        with torch.inference_mode():native=self.lm.lm_head(self.reference(**original_kwargs).last_hidden_state[:,-1])[0]
        reverse=dict(baseline,path='reverse_null',layers=list(range(1,57)))
        null,_=self.forward(value,record,reverse)
        late,_=self.forward(value,record,dict(baseline,path='audio_to_options',layers=[56]))
        _,audit=self.forward(value,record,config.conditions()[1]);restored,_=self.forward(value,record,baseline)
        if before!=state_digest(self.instance.model):raise ValueError('model values changed')
        def diagnostic(z):return dict(finite=bool(torch.isfinite(z).all()),exact=bool(torch.equal(clean,z)),
            max_abs_error=float((clean-z).abs().max()),full_top1_equal=bool(torch.equal(clean.argmax(),z.argmax())),
            label_top1_equal=bool(torch.equal(clean[[x for x in record['candidate_token_ids'] if x is not None]].argmax(),
                z[[x for x in record['candidate_token_ids'] if x is not None]].argmax())))
        return dict(status='PASS',numeric_control_policy='diagnostic_only_no_thresholds',
            native_reference_status='RECORDED',native_max_abs_error=float((clean-native).abs().max()),
            native_top1_equal=bool(torch.equal(clean.argmax(),native.argmax())),
            diagnostics={name:diagnostic(v) for name,v in (('native_no_hooks_2d',native),('repeat',repeat),('reverse_null',null),
                ('last56_audio_options',late),('restored',restored))},active_window_audit=audit,state_unchanged=True)
