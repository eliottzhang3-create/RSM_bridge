"""Native prefix construction; read-only post-block observations and interventions."""
import contextlib
import math
import torch
from . import model as native
from . import inputs

VIEWS = ('audio_mean','valid_text_mean','answer_readout')


class PrefixCaptured(Exception):
    pass


def load(args, device='cuda:0'):
    instance,audit=native.construct(args,device=device,dtype='bfloat16')
    lm=instance.model.text_model.model
    if len(lm.model.layers)!=32 or lm.config.hidden_size!=960:
        raise ValueError('expected original thirty-two-layer width960 model')
    return Runtime(instance),audit


class Runtime:
    def __init__(self, instance, audio_tokens=50):
        self.instance=instance
        self.lm=instance.model.text_model.model
        self.original=tuple(self.lm.model.layers)
        self.audio_tokens=audio_tokens
        self.text_start=audio_tokens+2
        self.device=instance.device
        self.dtype=instance.dtype
        self.silent_audio=None

    def prefix(self, record):
        """Stop the existing public native API immediately before HF generation."""
        captured={}
        def capture(**kwargs):
            captured.update(prefix=kwargs['inputs_embeds'].detach().cpu().clone(),
                            mask=kwargs['attention_mask'].detach().cpu().clone())
            raise PrefixCaptured()
        had='generate' in self.lm.__dict__;old=self.lm.__dict__.get('generate')
        self.lm.generate=capture
        try:
            with inputs.paths(record) as paths, torch.inference_mode(), torch.autocast(device_type=self.device.type,enabled=False):
                try:self.instance(audio=paths,prompt=record['base_prompt'])
                except PrefixCaptured:pass
        finally:
            if had:self.lm.generate=old
            else:del self.lm.generate
        tokens=self.instance._tokenize(record['prompt_normalized'])
        if tokens['input_ids'][0].cpu().tolist()!=record['prompt_ids']:
            raise ValueError('native runtime prompt IDs differ from frozen native inputs')
        self.validate_prefix(captured,record)
        return captured

    def validate_prefix(self, value, record):
        p,m=value['prefix'],value['mask']
        if (p.shape!=(1,self.text_start+len(record['prompt_ids']),self.lm.config.hidden_size)
                or p.dtype!=self.dtype or m.shape!=p.shape[:2] or not bool((m==1).all())
                or not bool(torch.isfinite(p).all())):
            raise ValueError('invalid native compact prefix/mask/dtype')
        with torch.inference_mode():
            sep=self.instance.model.sep_token.detach().cpu()
            text=self.lm.get_input_embeddings()(torch.tensor([record['prompt_ids']],device=self.device)).cpu()
        if not (torch.equal(p[0,0],sep) and torch.equal(p[0,self.text_start-1],sep)
                and torch.equal(p[:,self.text_start:],text)):
            raise ValueError('native SEP/text prefix positions differ')

    def silence(self, value):
        if self.silent_audio is None:
            instance=self.instance
            wave=torch.zeros(1,480000,dtype=torch.float32)
            mask=torch.ones_like(wave)
            with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
                wave,mask=instance.to_mono(wave,mask)
                wave,mask=instance.crop_or_pad(wave,mask)
                features=instance.feature_extractor(wave,mask)
                features={k:v.to(device=self.device,dtype=self.dtype) if v.is_floating_point() and k!='attention_mask'
                          else v.to(self.device) for k,v in features.items()}
                encoded,am=instance.model.audio_encoder(features)
                projected,am=instance.model.projector(encoded,am)
            if projected.shape!=(1,self.audio_tokens,self.lm.config.hidden_size) or not bool((am==1).all()):
                raise ValueError('silent waveform did not produce the native fifty audio tokens')
            self.silent_audio=projected.cpu().contiguous()
        out={k:v.clone() for k,v in value.items()}
        out['prefix'][:,1:self.text_start-1]=self.silent_audio
        return out

    @contextlib.contextmanager
    def route(self, drop):
        drop=tuple(drop)
        if len(set(drop))!=len(drop) or any(i<1 or i>len(self.original) for i in drop):
            raise ValueError('invalid original physical layer IDs')
        if tuple(self.lm.model.layers)!=self.original:raise RuntimeError('nested/dirty layer route')
        self.lm.model.layers=torch.nn.ModuleList(layer for i,layer in enumerate(self.original,1) if i not in drop)
        try:yield
        finally:self.lm.model.layers=torch.nn.ModuleList(self.original)

    def forward(self,value,*,drop=(),capture=None,patch_layer=None,patch=None,identity_reference=False,use_cache=False):
        prefix=value['prefix'].to(self.device);mask=value['mask'].to(self.device)
        if prefix.dtype!=self.dtype:raise ValueError('forward prefix is not resident BF16')
        if patch_layer is not None and (capture is not None or drop or not 0<=patch_layer<=len(self.original)):
            raise ValueError('patch must be an independent full-layer forward')
        if patch_layer is not None and (not isinstance(patch,torch.Tensor)
                or patch.shape!=(1,prefix.shape[1]-self.text_start,prefix.shape[2])
                or patch.dtype!=self.dtype or not bool(torch.isfinite(patch).all())):
            raise ValueError('patch must contain every native text position at the resident dtype/width')
        if patch_layer==0:
            prefix=prefix.clone();prefix[:,self.text_start:]=patch.to(self.device)
        collected=[];trace=[];handles=[]
        def observer(i):
            def after(_module,args,output):
                trace.append(i)
                hidden=output[0] if isinstance(output,tuple) else output
                if hidden.dtype!=self.dtype or hidden.shape!=prefix.shape or not bool(torch.isfinite(hidden).all()):
                    raise ValueError('post-block output shape/dtype/values differ')
                if identity_reference and i in drop:
                    hidden=args[0]
                if patch_layer==i:
                    hidden=hidden.clone();hidden[:,self.text_start:]=patch.to(self.device)
                if capture=='text':collected.append(hidden[0,self.text_start:].detach().cpu().clone())
                elif capture=='pooled':
                    h=hidden[0].float()
                    collected.append(torch.stack((h[1:self.text_start-1].mean(0),h[self.text_start:].mean(0),h[-1])).cpu())
                if (identity_reference and i in drop) or patch_layer==i:
                    return (hidden,*output[1:]) if isinstance(output,tuple) else hidden
            return after
        for i,layer in enumerate(self.original,1):handles.append(layer.register_forward_hook(observer(i)))
        try:
            with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False), self.route(() if identity_reference else drop):
                output=self.lm(inputs_embeds=prefix,attention_mask=mask,use_cache=use_cache,return_dict=True)
                logits=output.logits[0,-1].detach().cpu().contiguous()
            wanted=list(range(1,len(self.original)+1)) if identity_reference else [i for i in range(1,len(self.original)+1) if i not in drop]
            if trace!=wanted or logits.dtype!=self.dtype or not bool(torch.isfinite(logits).all()):
                raise ValueError(f'invalid layer execution or BF16 logits: {trace}')
            return logits,torch.stack(collected) if collected else None
        finally:
            for h in handles:h.remove()

    def controls(self,value,*,tracing=False,drop=None):
        clean,_=self.forward(value)
        cached,_=self.forward(value,use_cache=True)
        if not torch.equal(clean,cached):raise ValueError('no-cache prefill differs from native cache prefill')
        observed,states=self.forward(value,capture='text' if tracing else 'pooled')
        if not torch.equal(clean,observed):raise ValueError('read-only capture changed baseline logits')
        report=dict(status='PASS',resident_dtype=str(self.dtype),logits_dtype=str(clean.dtype),
                    cache_prefill_equal=True,capture_equal=True,text_start=self.text_start)
        if drop is not None:
            routed,_=self.forward(value,drop=drop)
            reference,_=self.forward(value,drop=drop,identity_reference=True)
            restored,_=self.forward(value)
            if not torch.equal(routed,reference) or not torch.equal(clean,restored):raise ValueError('independent layer bypass reference/restoration failed')
            report.update(drop=list(drop),identity_reference_equal=True,baseline_restored=True)
        if tracing:
            corrupt=self.silence(value)
            silent,_=self.forward(corrupt)
            zero,_=self.forward(corrupt,patch_layer=0,patch=value['prefix'][:,self.text_start:])
            last,_=self.forward(corrupt,patch_layer=len(self.original),patch=states[-1].unsqueeze(0))
            recaptured,again=self.forward(value,capture='text')
            if not (torch.equal(zero,silent) and torch.equal(last,clean) and torch.equal(states,again) and torch.equal(recaptured,clean)):
                raise ValueError('layer0/layer32/recapture raw-state controls failed')
            report.update(layer0_equals_silence=True,layer32_full_vocab_equals_clean=True,recapture_equal=True)
        return report


def decision(record, logits):
    """Full-vocabulary FP32 normalization, FP64 exp; original choice slots."""
    if logits.ndim!=1 or not bool(torch.isfinite(logits).all()):raise ValueError('invalid full-vocabulary logits')
    logp=logits.float().log_softmax(-1)
    scores=[float(logp[i]) if valid else None for i,valid in zip(record['candidate_token_ids'],record['choice_valid_mask'])]
    pred=max((i for i,s in enumerate(scores) if s is not None),key=lambda i:scores[i])
    gold=record['gold_index']
    return dict(logprobs=scores,probabilities=[math.exp(s) if s is not None else None for s in scores],
                predicted_index=pred,correct=gold is not None and pred==gold,
                gold_probability=math.exp(float(logp[record['candidate_token_ids'][gold]])) if gold is not None else None)


def same_decision(actual,saved):
    for key in ('logprobs','predicted_index','correct'):
        if actual[key]!=saved[key]:raise ValueError(f'recomputed decision differs: {key}')
    for a,b in zip([*actual['probabilities'],actual['gold_probability']],[*saved['probabilities'],saved['gold_probability']]):
        if a is None or b is None:
            if a!=b:raise ValueError('probability null slot differs')
        elif abs(a-b)>8*max(math.ulp(a),math.ulp(b)):
            raise ValueError('derived FP64 exp probability differs by more than 8 ULP')
