"""49 shared blocks, five complete-sequence 7-block codas; original gate frozen."""
import copy
import time
import numpy as np
from samsone356m_loop_adqa_mmar_analysis import runtime as original
from samsone356m_loop_adqa_mmar_analysis.metrics import readout
from . import config


def construct(a,device='cpu'):
    runner,audit=original.construct(a,device=device)
    return Runtime(runner.instance,'loop'),audit


def gates_and_states(h2,c3,g3,h3):
    """G3 is the actual tensor, never its scalar mean; endpoints stay exact."""
    import torch
    for name in config.CONDITIONS:
        if name=='zero':g,h=torch.zeros_like(g3),h2
        elif name=='learned':g,h=g3,h3
        elif name=='one':g,h=torch.ones_like(g3),c3
        else:
            g=.5*g3 if name=='half_learned' else g3+.5*(1.-g3)
            h=g*c3+(1.-g)*h2
        yield name,g,h


def gate_summary(gate,regions):
    x=gate[0].detach().cpu().double().numpy()
    result={}
    for name,index in (('all',slice(None)),('without_sep',np.array([r not in ('sep_before','sep_after') for r in regions])),
                       ('readout',slice(-1,None)),('audio',np.array(regions)=='audio')):
        v=x[index]
        result[name]=dict(tokens=len(v),mean=float(v.mean()),std=float(v.std()),
            quantiles={str(q):float(np.quantile(v,q)) for q in (0,.05,.25,.5,.75,.95,1)})
    return result


def final_metrics(logits,row,candidates):
    import torch
    result,_=readout(logits,row,candidates)
    local=logits.detach().cpu().double()[candidates]
    result['gold_group_nll']=float(torch.logsumexp(local,0)-torch.logsumexp(local[row['gold_slots']],0))
    return result


class Runtime(original.Runtime):
    def sweep(self,value,description,row,controls=False,completed=None,on_condition=None):
        """Callback durably saves each condition; completed conditions are not read out again."""
        import torch
        from transformers.models.llama.modeling_llama import create_causal_mask
        completed=set(completed or ())
        if not completed<=set(config.CONDITIONS):raise ValueError('unknown saved gate condition')
        if completed==set(config.CONDITIONS):return {}
        prefix,mask=value['inputs_embeds'],value['attention_mask']
        if (prefix.ndim!=3 or prefix.shape[0]!=1 or prefix.shape[1]!=description['readout']+1
                or len(description['regions'])!=prefix.shape[1] or mask.shape!=prefix.shape[:2]
                or not bool((mask==1).all()) or prefix.dtype!=torch.float32 or not bool(torch.isfinite(prefix).all())):
            raise ValueError('full valid FP32 batch1 sequence/readout/regions required')
        start=time.monotonic();trace=[];result={}
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            positions=torch.arange(prefix.shape[1],device=prefix.device);ids=positions[None,:]
            causal=create_causal_mask(config=self.decoder.config,input_embeds=prefix,attention_mask=mask,
                cache_position=positions,past_key_values=None,position_ids=ids)
            rope=self.decoder.rotary_emb(prefix,ids)
            def block(h,i,branch):
                trace.append((branch,i+1))
                out=self.decoder.layers[i](h,attention_mask=causal,position_ids=ids,past_key_value=None,
                    cache_position=positions,position_embeddings=rope)
                if out.shape!=prefix.shape or out.dtype!=torch.float32 or not bool(torch.isfinite(out).all()):
                    raise ValueError('invalid intermediate block output')
                return out
            h=prefix
            for i in range(13):h=block(h,i,'shared')
            gate_calls=0
            for t in range(1,4):
                previous=h
                for i in range(13,25):h=block(h,i,'shared')
                candidate=h;h,g=self._gate(candidate,previous);gate_calls+=1
                if (g.shape!=prefix.shape or h.shape!=prefix.shape or not bool(torch.isfinite(h).all())
                        or not bool(torch.isfinite(g).all()) or not bool(((g>=0)&(g<=1)).all())):
                    raise ValueError('trained full-sequence gate invalid')
            h2,c3,g3,h3=previous,candidate,g,h
            for name,gate,state in gates_and_states(h2,c3,g3,h3):
                if name in completed:continue
                for i in range(25,32):state=block(state,i,name)
                logits=self.lm.lm_head(self.decoder.norm(state)[:,-1])[0]
                checks={}
                if controls and name=='learned':
                    from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
                    ref=copy.copy(self.decoder);ref.__class__=RecurrentDecoder
                    ref.config=copy.deepcopy(self.decoder.config);ref.config.use_cache=False
                    expected=self.lm.lm_head(ref(inputs_embeds=prefix,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])[0]
                    cached=self.lm.lm_head(self.decoder(inputs_embeds=prefix,attention_mask=mask,use_cache=True).last_hidden_state[:,-1])[0]
                    for label,z in (('training_no_cache',expected),('cached_prefill',cached)):
                        if z.shape!=logits.shape or not bool(torch.isfinite(z).all()):raise ValueError('invalid reference logits')
                        checks[label]=dict(max_abs_logit_difference=float((logits-z).abs().max()),
                            exact=bool(torch.equal(logits,z)),full_top1_equal=bool(torch.equal(logits.argmax(),z.argmax())),
                            label_top1_equal=bool(torch.equal(logits[description['candidate_ids']].argmax(),z[description['candidate_ids']].argmax())))
                item=dict(metrics=final_metrics(logits,row,description['candidate_ids']),gate=gate_summary(gate,description['regions']),
                    controls=checks,readout='real_L26_32_norm_head_last_prompt',
                    shared_block_calls=49,coda_block_calls=7,original_gate_calls=3,seconds_since_prompt_start=time.monotonic()-start)
                result[name]=item
                self.verify()
                if on_condition is not None:on_condition(name,item)
            expected=list(range(1,14))+list(range(14,26))*3
            if [i for branch,i in trace if branch=='shared']!=expected or gate_calls!=3:
                raise ValueError('shared 49-block/three-original-gate schedule changed')
            for name in result:
                if [i for branch,i in trace if branch==name]!=list(range(26,33)):
                    raise ValueError('condition did not execute the actual full coda')
            if len(trace)!=49+7*len(result):raise ValueError('unexpected block execution')
        self.verify()
        return result
