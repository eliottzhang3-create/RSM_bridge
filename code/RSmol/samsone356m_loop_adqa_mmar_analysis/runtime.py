"""Original blocks and trained gate, seven boundaries, complete-sequence coda exits."""
import copy
import importlib
import time
import numpy as np
from samsone_stage1 import common
from . import config, metrics


class PrefixCaptured(Exception):
    pass


def construct(a,device='cpu'):
    forwarded=copy.copy(a);forwarded.model=config.MODELS[a.model]['key']
    instance,audit=importlib.import_module(config.MODELS[a.model]['backend']).construct(forwarded,device=device,dtype='float32')
    return Runtime(instance,a.model),audit


class Runtime:
    def __init__(self,instance,model):
        import torch
        self.instance,self.model,self.device=instance,model,instance.device
        self.lm=instance.model.text_model.model;self.decoder=self.lm.model
        if (model not in config.MODELS or len(self.decoder.layers)!=32
                or (model=='loop')!=hasattr(self.decoder,'shared_gate')):
            raise ValueError('wrong architecture for registered model')
        if any(m.training for m in instance.model.modules()) or any(p.requires_grad or p.dtype!=torch.float32 for p in instance.model.parameters()):
            raise ValueError('eval/frozen/FP32 required')
        self.parameters={n:id(p) for n,p in instance.model.named_parameters()}

    def verify(self):
        if self.parameters!={n:id(p) for n,p in self.instance.model.named_parameters()}:
            raise ValueError('model Parameter objects changed')
        if self.instance.model.text_model.embedding_layer.weight is not self.lm.lm_head.weight:
            raise ValueError('embedding/head tie changed')

    def capture(self,path,description):
        """The public frontend constructs the actual prefix and generation kwargs once."""
        import torch
        saved={};had='generate' in self.lm.__dict__;old=self.lm.__dict__.get('generate')
        encoder_calls=[]
        handle=self.instance.model.audio_encoder.register_forward_hook(lambda *_:encoder_calls.append(1))
        def capture(**kw):
            saved.update(kw)
            raise PrefixCaptured()
        self.lm.generate=capture
        try:
            with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
                try:
                    self.instance(audio=[path],prompt=description['prompt'])
                except PrefixCaptured:
                    pass
        finally:
            handle.remove()
            if had:self.lm.generate=old
            else:del self.lm.generate
        if len(encoder_calls)!=1 or not saved:
            raise ValueError('expected one native audio encoding and one prefix capture')
        prefix=saved['inputs_embeds'];mask=saved['attention_mask']
        if (prefix.shape!=(1,len(description['regions']),self.lm.config.hidden_size)
                or prefix.dtype!=torch.float32 or not bool(torch.isfinite(prefix).all()) or not bool((mask==1).all())):
            raise ValueError('native batch1 prefix/finite/mask differs')
        with torch.inference_mode():
            text=self.lm.get_input_embeddings()(torch.tensor([description['token_ids']],device=self.device))
        if (not torch.equal(prefix[:,52:],text) or not torch.equal(prefix[0,0],self.instance.model.sep_token)
                or not torch.equal(prefix[0,51],self.instance.model.sep_token)):
            raise ValueError('native audio50/SEP/text prefix differs')
        return saved

    def alternate(self,native,description):
        """Reuse this model's first52 audio/SEP positions, replace text only."""
        import torch
        with torch.inference_mode():
            text=self.lm.get_input_embeddings()(torch.tensor([description['token_ids']],device=self.device))
            prefix=torch.cat((native['inputs_embeds'][:,:52],text),1)
            return dict(inputs_embeds=prefix,attention_mask=torch.ones(prefix.shape[:2],device=self.device,dtype=torch.long))

    def generate(self,value,description):
        import torch
        start=time.monotonic()
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            output=self.lm.generate(**value)
        ids=output[0].detach().cpu().tolist()
        mapped=[self.instance.model.text_model.tokens_map[j] for j in ids]
        raw=self.instance.model.text_model.tokenizer.decode(mapped,skip_special_tokens=True)
        result=dict(generated_token_ids=ids,generated_original_token_ids=mapped,generated_text=raw.strip(),
            generated_text_before_strip=raw,prompt_normalized=description['normalized'],prompt_token_ids=description['token_ids'],
            stop_reason='eos_token' if ids and ids[-1]==0 else 'max_new_tokens',generation_seconds=time.monotonic()-start,
            implementation='original_HF_generate_with_public_API_captured_kwargs')
        from samsone_eval.storage import validate_generation
        validate_generation(result)
        self.verify()
        return result

    def _gate(self,candidate,previous):
        import torch
        captured=[]
        handle=self.decoder.shared_gate.linear.register_forward_hook(lambda _m,_v,out:captured.append(out))
        try:
            fused=self.decoder.shared_gate(candidate,previous)
        finally:
            handle.remove()
        if len(captured)!=1:
            raise ValueError('one trained linear per gate required')
        return fused,torch.sigmoid(captured[0])

    def analyze(self,value,description,row,controls=False):
        import torch
        from transformers.models.llama.modeling_llama import create_causal_mask
        prefix,mask=value['inputs_embeds'],value['attention_mask']
        start=time.monotonic();trace=[];anchor={};updates={};arrays={};readouts={};probabilities={};gate_means=[];gate_readout=[]
        if prefix.shape[1]!=description['readout']+1 or len(description['regions'])!=prefix.shape[1]:
            raise ValueError('last prompt readout/region length differs')
        def cpu(v):
            if v.dtype!=torch.float32 or not bool(torch.isfinite(v).all()):
                raise ValueError('nonfinite or non-FP32 boundary state')
            return v[0].detach().cpu().numpy().copy()
        def save(name,v):
            a=cpu(v);anchor[name]=metrics.state_summary(a,description['regions']);arrays[name]=a[-1].copy()
            return a
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            positions=torch.arange(prefix.shape[1],device=prefix.device)
            ids=positions[None,:]
            causal=create_causal_mask(config=self.decoder.config,input_embeds=prefix,attention_mask=mask,
                cache_position=positions,past_key_values=None,position_ids=ids)
            rope=self.decoder.rotary_emb(prefix,ids)
            def block(h,i,branch):
                trace.append((branch,i+1))
                return self.decoder.layers[i](h,attention_mask=causal,position_ids=ids,past_key_value=None,
                    cache_position=positions,position_embeddings=rope)
            def coda(h,name):
                for i in range(25,32):h=block(h,i,name)
                z=self.lm.lm_head(self.decoder.norm(h)[:,-1])[0]
                readouts[name],probabilities[name]=metrics.readout(z,row,description['candidate_ids'])
                return z
            hidden=prefix
            for i in range(13):hidden=block(hidden,i,'main')
            h0=save('H0' if self.model=='loop' else 'H13',hidden)
            exits={0:hidden}
            previous_update=None
            if self.model=='loop':
                old_array=h0
                for t in range(1,4):
                    previous=hidden
                    for i in range(13,25):hidden=block(hidden,i,'main')
                    candidate=save('C'+str(t),hidden)
                    hidden,gate=self._gate(hidden,previous)
                    current=save('H'+str(t),hidden);g=cpu(gate)
                    updates[str(t)]=metrics.update_summary(old_array,candidate,current,g,h0,previous_update,description['regions'])
                    gate_means.append(g.mean(0));gate_readout.append(g[-1])
                    previous_update=current.astype(np.float64)-old_array
                    old_array=current;exits[t]=hidden
                final=coda(hidden,'T3')
                for t in range(3):coda(exits[t],'T'+str(t))
                order=['T'+str(t) for t in range(4)]
                arrays['gate_mean_by_channel']=np.stack(gate_means)
                arrays['gate_readout_by_channel']=np.stack(gate_readout)
            else:
                for i in range(13,25):hidden=block(hidden,i,'main')
                save('H25',hidden)
                for i in range(25,32):hidden=block(hidden,i,'main')
                save('H32',hidden)
                final=self.lm.lm_head(self.decoder.norm(hidden)[:,-1])[0]
                readouts['Full'],probabilities['Full']=metrics.readout(final,row,description['candidate_ids'])
                order=['Full']
            checks={}
            if controls:
                if self.model=='loop':
                    from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
                    reference=copy.copy(self.decoder);reference.__class__=RecurrentDecoder
                    reference.config=copy.deepcopy(self.decoder.config);reference.config.use_cache=False
                    expected=self.lm.lm_head(reference(inputs_embeds=prefix,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])[0]
                else:
                    expected=self.lm.lm_head(self.decoder(inputs_embeds=prefix,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])[0]
                cached=self.lm.lm_head(self.decoder(inputs_embeds=prefix,attention_mask=mask,use_cache=True).last_hidden_state[:,-1])[0]
                if not bool(torch.isfinite(expected).all() and torch.isfinite(cached).all()):
                    raise ValueError('nonfinite reference logits')
                for name,z in (('no_cache_reference',expected),('cache_prefill_reference',cached)):
                    checks[name]=dict(max_abs_logit_difference=float((final-z).abs().max()),exact=torch.equal(final,z),
                        top1_equal=bool(torch.equal(final.argmax(),z.argmax())))
                checks['numeric_policy']='diagnostic_only_no_thresholds'
        main=[i for branch,i in trace if branch=='main']
        if self.model=='loop':
            expected_main=list(range(1,14))+list(range(14,26))*3
            if main!=expected_main or [i for b,i in trace if b=='T3']!=list(range(26,33)) or len(trace)!=77:
                raise ValueError('real-coda 56+21 block schedule differs')
        elif main!=list(range(1,33)) or len(trace)!=32:
            raise ValueError('Full32 schedule differs')
        transitions={order[i-1]+'_to_'+order[i]:dict(full_vocab_jsd=metrics.jsd(probabilities[order[i-1]],probabilities[order[i]]))
                     for i in range(1,len(order))}
        self.verify()
        return dict(anchors=anchor,updates=updates,exits={k:readouts[k] for k in order},transitions=transitions,
            controls=checks,trace=dict(block_calls=len(trace),main_with_native_coda=56 if self.model=='loop' else 32,
                extra_coda_calls=21 if self.model=='loop' else 0,gates=3 if self.model=='loop' else 0,
                final_norm_calls=4 if self.model=='loop' else 1,per_layer_states_collected=False,direct_lens=False),
            seconds=time.monotonic()-start),arrays
