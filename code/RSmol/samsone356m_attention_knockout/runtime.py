"""Native32 FP32 prefix readout with reversible all-head attention-edge masks."""
import copy
from contextlib import contextmanager
from samsone_stage1 import common
from samsone_stage1.runtime import tensor_fingerprint
from samsone_stage1.dataset import paths
from . import config


def state_digest(model):
    return common.sha({n:tensor_fingerprint(v) for n,v in model.state_dict().items()})


def construct(a,device='cpu'):
    if a.model=='original':
        from samsone356m_eval.runtime import construct as native
        instance,audit=native(a,device=device,dtype='float32')
        audit['initial_checkpoint_sha256']=audit['checkpoint_sha256']
    else:
        from samsone356m_s2_eval.runtime import construct as restored
        args=copy.copy(a);args.model='full'
        instance,audit=restored(args,device=device,dtype='float32')
    runtime=Runtime(instance)
    audit.update(text_config=runtime.lm.config.to_dict(),state_sha256=state_digest(instance.model),
                 attention_backend='sdpa',readout='last_prompt_query_no_cache')
    return runtime,audit


def masks(length,record,path,device):
    import torch
    if length!=record['readout']+1 or not record['option_union']:
        raise ValueError('mask/readout/options inventory differs')
    base=torch.zeros((1,1,length,length),device=device,dtype=torch.float32)
    base.masked_fill_(~torch.ones((length,length),device=device,dtype=torch.bool).tril(),float('-inf'))
    blocked=base.clone()
    if path=='audio_to_options':queries,keys=record['option_union'],list(range(1,51))
    elif path=='options_to_answer':queries,keys=[record['readout']],record['option_union']
    elif path=='reverse_null':queries,keys=list(range(1,51)),record['option_union']
    elif path=='baseline':queries,keys=[],[]
    else:raise ValueError('unregistered attention path')
    if (any(type(i) is not int or not 52<=i<record['readout'] for i in record['option_union']) or
            len(set(record['option_union']))!=len(record['option_union'])):
        raise ValueError('options must be distinct text positions before answer cue')
    if queries:
        q=torch.tensor(queries,device=device);k=torch.tensor(keys,device=device)
        blocked[0,0,q[:,None],k[None,:]]=float('-inf')
    removed=int((torch.isfinite(base)&~torch.isfinite(blocked)).sum())
    if not bool(torch.isfinite(blocked).any(-1).all()):raise ValueError('fully blocked query row prohibited')
    return base.contiguous(),blocked.contiguous(),removed


class PrefixCaptured(Exception):pass


class Runtime:
    def __init__(self,instance):
        import torch
        from transformers.models.llama.modeling_llama import LlamaModel
        self.instance=instance;self.lm=instance.model.text_model.model
        if type(self.lm.model) is not LlamaModel or len(self.lm.model.layers)!=32:
            raise ValueError('single-pass native32 Llama required')
        self.lm.set_attn_implementation('sdpa')
        if any(m.training for m in instance.model.modules()) or any(p.dtype!=torch.float32 or p.requires_grad for p in instance.model.parameters()):
            raise ValueError('complete model must be eval, frozen and FP32')
        self.device=instance.device
        self.parameter_ids={n:id(p) for n,p in instance.model.named_parameters()}
        self.active=False

    def verify_parameters(self):
        if self.parameter_ids!={n:id(p) for n,p in self.instance.model.named_parameters()}:
            raise ValueError('Parameter objects changed')
        if self.instance.model.text_model.embedding_layer.weight is not self.lm.lm_head.weight:
            raise ValueError('embedding/head tie lost')

    def prefix(self,record):
        import torch
        captured={};had='generate' in self.lm.__dict__;old=self.lm.__dict__.get('generate')
        def capture(**kw):
            captured.update(prefix=kw['inputs_embeds'].detach().clone(),mask=kw['attention_mask'].detach().clone())
            raise PrefixCaptured()
        self.lm.generate=capture
        try:
            with paths(record) as audio,torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
                try:self.instance(audio=audio,prompt=record['prompt'])
                except PrefixCaptured:pass
        finally:
            if had:self.lm.generate=old
            else:del self.lm.generate
        if not captured:raise ValueError('native prefix capture did not occur')
        prefix,mask=captured['prefix'],captured['mask']
        actual=self.instance._tokenize(record['prompt_normalized'])['input_ids'][0].cpu().tolist()
        if actual!=record['prompt_ids'] or prefix.shape!=(1,record['readout']+1,self.lm.config.hidden_size):
            raise ValueError('native prompt IDs/prefix positions differ')
        with torch.inference_mode():
            text=self.lm.get_input_embeddings()(torch.tensor([record['prompt_ids']],device=self.device))
        if (prefix.dtype!=torch.float32 or not torch.isfinite(prefix).all() or not bool((mask==1).all()) or
                not torch.equal(prefix[0,0],self.instance.model.sep_token) or
                not torch.equal(prefix[0,51],self.instance.model.sep_token) or not torch.equal(prefix[:,52:],text)):
            raise ValueError('native audio50/SEP/text/FP32 prefix audit failed')
        return captured

    @contextmanager
    def route(self,base,blocked,layers,observe=True):
        if self.active:raise ValueError('nested attention intervention')
        self.verify_parameters();self.active=True
        selected=set(layers);handles=[];trace=[]
        def before(number):
            def hook(_module,args,kwargs):
                kwargs=dict(kwargs);kwargs['attention_mask']=blocked if number in selected else base
                if observe:trace.append(number)
                return args,kwargs
            return hook
        try:
            for i,layer in enumerate(self.lm.model.layers,1):
                handles.append(layer.self_attn.register_forward_pre_hook(before(i),with_kwargs=True))
            yield trace
        finally:
            for handle in handles:handle.remove()
            self.active=False;self.verify_parameters()

    def forward(self,value,record,condition,observe=True):
        import torch
        base,blocked,removed=masks(value['prefix'].shape[1],record,condition['path'],self.device)
        with self.route(base,blocked,condition['layers'],observe) as trace,torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            out=self.lm.model(inputs_embeds=value['prefix'],attention_mask=base,use_cache=False,
                              position_ids=torch.arange(base.shape[-1],device=self.device)[None,:])
            logits=self.lm.lm_head(out.last_hidden_state[:,-1,:])[0]
        if (observe and trace!=list(range(1,33))) or logits.dtype!=torch.float32 or not bool(torch.isfinite(logits).all()):
            raise ValueError('invalid native32 intervention trajectory/logits')
        return logits,dict(removed_edges_per_head_per_layer=removed if condition['layers'] else 0,
                           selected_layers=condition['layers'],query_heads=self.lm.config.num_attention_heads)

    def controls(self,value,record):
        import torch
        before=state_digest(self.instance.model)
        condition=config.conditions()[0]
        baseline,_=self.forward(value,record,condition)
        repeated,_=self.forward(value,record,condition)
        unobserved,_=self.forward(value,record,condition,observe=False)
        # Native 2D/implicit causal SDPA can select another GQA/kernel path.
        # It is a diagnostic reference, not the formal explicit-4D baseline.
        # No numeric difference threshold or top1 equality gates this job.
        diagnostic=dict(numeric_control_policy='diagnostic_only_no_thresholds',
                        native_reference_status='RECORDED',native_max_abs_error=None,
                        native_finite=None,native_top1_equal=None,native_logits_exact=None)
        try:
            with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
                native=self.lm(inputs_embeds=value['prefix'],attention_mask=value['mask'],use_cache=False).logits[0,-1]
            finite=bool(torch.isfinite(native).all())
            diagnostic.update(native_finite=finite,native_logits_exact=torch.equal(native,baseline),
                              native_top1_equal=bool(torch.equal(native.argmax(),baseline.argmax())) if finite else None,
                              native_max_abs_error=float((native-baseline).abs().max()) if finite else None)
            del native
        except RuntimeError as exc:
            diagnostic.update(native_reference_status='ERROR_RECORDED',native_reference_error=repr(exc))
        reverse=dict(condition,path='reverse_null',layers=list(range(1,33)))
        null,_=self.forward(value,record,reverse)
        last=dict(condition,path='audio_to_options',layers=[32])
        late,_=self.forward(value,record,last)
        active=config.conditions()[1]
        self.forward(value,record,active)
        restored,_=self.forward(value,record,condition)
        if before!=state_digest(self.instance.model):raise ValueError('attention intervention mutated parameters')
        return dict(status='PASS',**diagnostic,repeat_exact=torch.equal(baseline,repeated),
                    observer_exact=torch.equal(baseline,unobserved),reverse_null_exact=torch.equal(baseline,null),
                    last32_audio_options_exact=torch.equal(baseline,late),restored_exact=torch.equal(baseline,restored),
                    state_unchanged=True,prefix=tensor_fingerprint(value['prefix']))
