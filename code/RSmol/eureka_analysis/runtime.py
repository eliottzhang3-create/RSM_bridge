"""Native Eureka embeddings and independent complete-Qwen3 interventions."""
from collections import OrderedDict
import contextlib
import math
from pathlib import Path
import tempfile
import torch
from eureka_audio import runtime as native, common
from . import config, audio

class PrefixCaptured(Exception): pass

class AnalysisControlError(ValueError):
    def __init__(self,report):
        self.report=report
        failed=[name for name,check in report.get('checks',{}).items() if not check['equal']]
        super().__init__('analysis forward controls failed: '+', '.join(failed))

def comparison(actual,expected):
    """Exact acceptance, with finite JSON diagnostics when equality fails."""
    shape_equal=actual.shape==expected.shape
    dtype_equal=actual.dtype==expected.dtype
    finite=bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    equal=shape_equal and dtype_equal and finite and torch.equal(actual,expected)
    report=dict(equal=bool(equal),shape_equal=shape_equal,dtype_equal=dtype_equal,finite=finite,
        actual_shape=list(actual.shape),expected_shape=list(expected.shape),
        actual_dtype=str(actual.dtype),expected_dtype=str(expected.dtype))
    if shape_equal and finite:
        diff=(actual.float()-expected.float()).abs()
        report.update(max_abs_error=float(diff.max()),mean_abs_error=float(diff.mean()),
            unequal_elements=int((actual!=expected).sum()))
    return report

def write_controls(rt,value,path,*,tracing=False):
    """Persist failed comparisons before propagating the original failure."""
    from . import storage
    try: report=rt.controls(value,tracing=tracing)
    except AnalysisControlError as exc:
        storage.write_json(path,exc.report)
        raise
    storage.write_json(path,report)
    return report

def load(a, device='cuda:0'):
    instance,report=native.construct(a,device=device)
    rt=Runtime(instance)
    if (rt.layers,rt.width,rt.lm.config.vocab_size)!=(config.LAYERS,config.HIDDEN,config.VOCAB):
        raise ValueError('expected complete published 28-layer width2048 Eureka')
    return rt,report

class Runtime:
    def __init__(self,instance):
        self.model=instance['model'];self.builder=instance['inputs'];self.device=instance['device']
        self.lm=self.model.backbone;self.blocks=tuple(self.lm.model.layers)
        self.layers=len(self.blocks);self.width=self.lm.config.hidden_size
        self.silent=OrderedDict()

    def _prefix(self,prepared,detail,prompt,*,reference=False):
        ids=prepared['input_ids'].to(self.device);types=prepared['token_type_ids'].to(self.device)
        # Batch one, full recording, no padding or packed sequences. An explicit
        # all-valid 2D mask prevents HF 4.57.6 from taking its packed-mask path
        # only in no-cache mode, while cached prefill uses is_causal + GQA.
        mask=torch.ones_like(ids)
        if ids.shape[1]>self.lm.config.max_position_embeddings: raise ValueError('full input exceeds context; no truncation')
        captured={}
        def before(_module,args,kwargs):
            captured.update(prefix=kwargs['inputs_embeds'].detach().cpu().clone(),
                mask=None if kwargs.get('attention_mask') is None else kwargs['attention_mask'].detach().cpu().clone(),
                position_ids=None if kwargs.get('position_ids') is None else kwargs['position_ids'].detach().cpu().clone())
            if not reference: raise PrefixCaptured()
        h=self.lm.register_forward_pre_hook(before,with_kwargs=True)
        try:
            with torch.inference_mode(),native.autocast(self.device):
                try:
                    output=self.model(input_ids=ids,token_type_ids=types,attention_mask=mask,
                        mel_batch_list=prepared['mels'].to(device=self.device,dtype=torch.bfloat16),
                        use_cache=False,return_dict=True)
                    captured['native_logits']=output.logits[0,-1].detach().cpu().clone()
                except PrefixCaptured: pass
        finally: h.remove()
        if 'prefix' not in captured: raise ValueError('native backbone boundary was not reached')
        captured.update(audio_positions=(types[0]==3).nonzero().flatten().cpu(),
                        text_positions=(types[0]!=3).nonzero().flatten().cpu(),
                        input_ids=ids.cpu(),token_type_ids=types.cpu(),detail=detail,prompt=prompt)
        p=captured['prefix'];text=captured['text_positions']
        if (p.shape!=(1,ids.shape[1],self.width) or p.dtype!=torch.bfloat16
                or not bool(torch.isfinite(p).all()) or not len(text) or text[-1].item()!=p.shape[1]-1
                or not torch.equal(captured['mask'],mask.cpu())):
            raise ValueError('invalid native multimodal prefix')
        with torch.inference_mode():
            expected=self.lm.get_input_embeddings()(ids[:,text.to(ids.device)]).cpu()
        if not torch.equal(expected,p[:,text]): raise ValueError('native text embeddings changed')
        return captured

    def prefix(self,record,*,reference=False):
        with audio.paths(record) as path:
            prepared,detail=self.builder.prepare(path,record['prompt'])
        parts=record['template_parts_ids'];n=detail['audio_tokens']
        expected=parts[0]+[common.TOKENS['<|audio_start|>']]+[common.TOKENS['<|audio_pad|>']]*n+[
            common.TOKENS['<|audio_end|>']]+parts[1]
        if prepared['input_ids'][0].tolist()!=expected: raise ValueError('native expanded tokens differ from frozen template')
        return self._prefix(prepared,detail,record['prompt'],reference=reference)

    def silence(self,value):
        import numpy as np
        import soundfile as sf
        d=value['detail']
        key=tuple(d[k] for k in ('source_rate','source_channels','source_samples','resampled_samples','padded_samples','audio_tokens'))
        if key not in self.silent:
            with tempfile.TemporaryDirectory(prefix='eureka_same_length_silence_') as tmp:
                path=Path(tmp)/'silence.wav'
                # FLOAT WAV preserves the exact source frame count and channel count.
                sf.write(path,np.zeros((d['source_samples'],d['source_channels']),dtype=np.float32),
                         d['source_rate'],subtype='FLOAT')
                prepared,detail=self.builder.prepare(path,value['prompt'])
            for name in ('source_rate','source_channels','source_samples','resampled_samples','padded_samples','audio_tokens','mel_shape'):
                if detail[name]!=d[name]: raise ValueError(f'same-length silence shape differs: {name}')
            corrupted=self._prefix(prepared,detail,value['prompt'])
            if (not torch.equal(corrupted['input_ids'],value['input_ids'])
                    or not torch.equal(corrupted['token_type_ids'],value['token_type_ids'])
                    or not torch.equal(corrupted['prefix'][:,value['text_positions']],value['prefix'][:,value['text_positions']])):
                raise ValueError('silence changed text tokens, positions or embeddings')
            self.silent[key]=corrupted['prefix'][:,value['audio_positions']].clone()
            while len(self.silent)>2: self.silent.popitem(last=False)
        self.silent.move_to_end(key)
        result={**value,'prefix':value['prefix'].clone()}
        result['prefix'][:,value['audio_positions']]=self.silent[key]
        return result

    def forward(self,value,*,capture=None,patch_layer=None,patch=None,use_cache=False,trace=None):
        if tuple(self.lm.model.layers)!=self.blocks: raise ValueError('Qwen3 physical layers changed')
        prefix=value['prefix'].to(self.device);text=value['text_positions'].to(self.device)
        canonical=torch.arange(prefix.shape[1]).unsqueeze(0)
        mask=value['mask']
        if mask is None or mask.shape!=prefix.shape[:2] or not bool((mask==1).all()):
            raise ValueError('analysis requires an explicit all-valid 2D attention mask')
        if value['position_ids'] is not None and not torch.equal(value['position_ids'],canonical):
            raise ValueError('native RoPE positions must retain the original zero-based full prefix')
        if patch_layer is not None:
            if (capture is not None or not 0<=patch_layer<=self.layers or not isinstance(patch,torch.Tensor)
                    or patch.shape!=(1,len(text),self.width) or patch.dtype!=torch.bfloat16
                    or not bool(torch.isfinite(patch).all())): raise ValueError('invalid independent all-text patch')
            if patch_layer==0:
                prefix=prefix.clone();prefix[:,text]=patch.to(self.device)
        states=[];layer_trace=[];handles=[];norm=[];rotary=[]
        def before_first(_m,args,kwargs):
            hidden=args[0] if args else kwargs['hidden_states']
            states.append(hidden[0,-1].detach().cpu().clone())
        def after(index):
            def hook(_module,args,output):
                layer_trace.append(index);hidden=output[0] if isinstance(output,tuple) else output
                if hidden.shape!=prefix.shape or hidden.dtype!=torch.bfloat16 or not bool(torch.isfinite(hidden).all()):
                    raise ValueError('raw Qwen3 block shape/dtype/finite differs')
                if index==patch_layer:
                    hidden=hidden.clone();hidden[:,text]=patch.to(self.device)
                if capture=='text': states.append(hidden[0,text].detach().cpu().clone())
                if capture=='boundaries': states.append(hidden[0,-1].detach().cpu().clone())
                if index==patch_layer: return (hidden,*output[1:]) if isinstance(output,tuple) else hidden
            return hook
        def norm_input(_m,args): norm.append(args[0][0,-1].detach().cpu().clone())
        def positions(_m,args,kwargs):
            pos=kwargs.get('position_ids',args[1] if len(args)>1 else None)
            if pos is None: raise ValueError('actual rotary position IDs unavailable')
            rotary.append(pos.detach().cpu().clone())
        def attention_before(_module,args,kwargs):
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            actual_mask=kwargs.get('attention_mask')
            trace.update(query_shape=list(hidden.shape),
                attention_mask_shape=None if actual_mask is None else list(actual_mask.shape),
                attention_mask_dtype=None if actual_mask is None else str(actual_mask.dtype),
                effective_is_causal=bool(hidden.shape[1]>1 and actual_mask is None),
                past_key_values_present=kwargs.get('past_key_values') is not None)
        if capture=='boundaries': handles.append(self.blocks[0].register_forward_pre_hook(before_first,with_kwargs=True))
        for i,block in enumerate(self.blocks,1): handles.append(block.register_forward_hook(after(i)))
        handles.append(self.lm.model.norm.register_forward_pre_hook(norm_input))
        handles.append(self.lm.model.rotary_emb.register_forward_pre_hook(positions,with_kwargs=True))
        if trace is not None:
            handles.append(self.blocks[0].self_attn.register_forward_pre_hook(attention_before,with_kwargs=True))
        try:
            with torch.inference_mode(),native.autocast(self.device):
                out=self.lm(inputs_embeds=prefix,
                    attention_mask=mask.to(self.device),
                    position_ids=None if value['position_ids'] is None else value['position_ids'].to(self.device),
                    use_cache=use_cache,output_hidden_states=True,return_dict=True)
                logits=out.logits[0,-1].detach().cpu().contiguous()
            expected=value['position_ids']
            if expected is None: expected=canonical
            if (layer_trace!=list(range(1,self.layers+1)) or len(rotary)!=1 or not torch.equal(rotary[0],expected)
                    or logits.shape!=(self.lm.config.vocab_size,) or not torch.isfinite(logits).all()
                    or len(norm)!=1): raise ValueError('full-layer execution, RoPE or logits differ')
            if capture=='boundaries' and (not torch.equal(states[0],prefix[0,-1].cpu()) or not torch.equal(states[-1],norm[0])):
                raise ValueError('h0 or raw h28 is not the actual input/final norm boundary')
            return logits,torch.stack(states) if states else None
        finally:
            for h in handles: h.remove()

    def boundaries(self,value): return self.forward(value,capture='boundaries')

    def controls(self,value,*,tracing=False):
        report=dict(status='FAILED',checks={},first_layer_attention={},
            mask_policy='explicit_all_valid_2D_same_causal_dispatch_v2',equality='exact_no_tolerance',layers=self.layers,
            text_positions=value['text_positions'].tolist(),audio_positions=value['audio_positions'].tolist())
        checks=report['checks'];routes=report['first_layer_attention']
        def run(name,**kwargs):
            routes[name]={}
            return self.forward(value,trace=routes[name],**kwargs)
        base,_=run('no_cache')
        cached,_=run('cache_prefill',use_cache=True)
        observed,states=run('capture',capture='text' if tracing else 'boundaries')
        repeat,again=run('repeat',capture='text' if tracing else 'boundaries')
        checks.update(cache_prefill_logits=comparison(cached,base),capture_logits=comparison(observed,base),
            repeated_logits=comparison(repeat,base),repeated_states=comparison(again,states))
        if 'native_logits' not in value:
            raise ValueError('native outer Eureka logits required for controls')
        checks['native_prefill_logits']=comparison(base,value['native_logits'])
        expected_shape=list(value['prefix'].shape)
        checks['attention_dispatch']=dict(equal=all(
            route.get('query_shape')==expected_shape and route.get('attention_mask_shape') is None
            and route.get('effective_is_causal')==(expected_shape[1]>1) for route in routes.values()),
            required='same_full_query_shape_no_explicit_4D_mask_SDPA_causal_flag')
        if any(not c['equal'] for c in checks.values()): raise AnalysisControlError(report)
        if tracing:
            silent=self.silence(value);sl,_=self.forward(silent)
            zero,_=self.forward(silent,patch_layer=0,patch=value['prefix'][:,value['text_positions']])
            last,_=self.forward(silent,patch_layer=self.layers,patch=states[-1].unsqueeze(0))
            checks.update(layer0_logits=comparison(zero,sl),last_layer_logits=comparison(last,base))
            if any(not c['equal'] for c in checks.values()): raise AnalysisControlError(report)
            report.update(layer0_equals_silence=True,last_layer_full_vocab_equals_clean=True)
        else: report.update(h0_equals_native_input=True,h28_equals_final_norm_input=True)
        report.update(status='PASS',native_prefill_equal=True,cache_prefill_equal=True,
            capture_logits_equal=True,recapture_equal=True)
        return report

def decision(record,logits):
    if logits.shape!=(config.VOCAB,) or not bool(torch.isfinite(logits).all()): raise ValueError('invalid full-vocabulary logits')
    logp=logits.float().log_softmax(-1)
    scores=[float(logp[i]) if enabled else None for i,enabled in zip(record['candidate_token_ids'],record['choice_valid_mask'])]
    pred=max((i for i,v in enumerate(scores) if v is not None),key=lambda i:scores[i]);gold=record['gold_index']
    return dict(logprobs=scores,probabilities=[math.exp(v) if v is not None else None for v in scores],
        predicted_index=pred,correct=gold is not None and gold==pred,
        gold_probability=None if gold is None else math.exp(scores[gold]))

def same_decision(actual,saved):
    for key in ('logprobs','predicted_index','correct'):
        if actual[key]!=saved[key]: raise ValueError(f'replay candidate decision differs: {key}')
    for a,b in zip([*actual['probabilities'],actual['gold_probability']],[*saved['probabilities'],saved['gold_probability']]):
        if a is None or b is None:
            if a!=b: raise ValueError('replay null candidate differs')
        elif abs(a-b)>8*max(math.ulp(a),math.ulp(b)): raise ValueError('replay derived FP64 exp differs')
