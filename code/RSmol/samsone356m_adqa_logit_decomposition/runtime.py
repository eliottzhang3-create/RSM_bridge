"""Shared 49 blocks/three natural gates, three independent complete real codas:70 blocks."""
import copy
from samsone356m_loop_adqa_mmar_analysis.runtime import Runtime as PublicRuntime
from samsone356m_attention_knockout.runtime import state_digest
from . import config,inputs


def construct(a,device='cpu'):
    from samsone356m_s2_concat_gate_eval.runtime import construct as restored
    instance,audit=restored(a,device=device,dtype='float32')
    engine=Runtime(instance)
    audit.update(text_config=engine.lm.config.to_dict(),state_sha256=state_digest(instance.model),attention_backend='sdpa')
    return engine,audit


class Runtime(PublicRuntime):
    def __init__(self,instance):
        super().__init__(instance,'loop');self.lm.set_attn_implementation('sdpa')

    def prefix(self,a,record):
        d=dict(prompt=record['prompt'],token_ids=record['prompt_ids'],regions=[None]*(record['readout']+1))
        return self.capture(inputs.data.audio_path(a,record),d)

    def extract(self,value,record,controls=False):
        import torch
        import numpy as np
        from transformers.models.llama.modeling_llama import create_causal_mask
        x,mask=value['inputs_embeds'],value['attention_mask']
        if x.shape!=(1,record['readout']+1,self.lm.config.hidden_size) or x.dtype!=torch.float32 or not bool((mask==1).all()):
            raise ValueError('full native FP32 prefix/readout required')
        trace=[];gates=[];anchors={};outputs=[]
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            positions=torch.arange(x.shape[1],device=x.device);ids=positions[None,:]
            causal=create_causal_mask(config=self.decoder.config,input_embeds=x,attention_mask=mask,
                cache_position=positions,past_key_values=None,position_ids=ids)
            rope=self.decoder.rotary_emb(x,ids)
            def block(h,k,branch):
                trace.append((branch,k))
                h=self.decoder.layers[k-1](h,attention_mask=causal,position_ids=ids,past_key_value=None,
                    cache_position=positions,position_embeddings=rope)
                if h.shape!=x.shape or h.dtype!=torch.float32 or not bool(torch.isfinite(h).all()):raise ValueError('invalid block state')
                return h
            h=x
            for k in range(1,14):h=block(h,k,'shared')
            for t in (1,2,3):
                previous=h
                for k in range(14,26):h=block(h,k,'shared')
                h=self.decoder.shared_gate(h,previous);gates.append(len(trace));anchors[t]=h
            for t in (1,2,3):
                h=anchors[t]
                for k in range(26,33):h=block(h,k,'T'+str(t))
                z=self.lm.lm_head(self.decoder.norm(h)[:,-1])[0]
                if z.shape!=(config.VOCAB,) or z.dtype!=torch.float32 or not bool(torch.isfinite(z).all()):raise ValueError('invalid34111 FP32 logits')
                outputs.append(z.detach().cpu().numpy().copy())
            checks={}
            if controls:
                from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
                ref=copy.copy(self.decoder);ref.__class__=RecurrentDecoder
                ref.config=copy.deepcopy(self.decoder.config);ref.config.use_cache=False
                native=self.lm.lm_head(ref(inputs_embeds=x,attention_mask=mask,use_cache=False).last_hidden_state[:,-1])[0]
                cached=self.lm.lm_head(self.decoder(inputs_embeds=x,attention_mask=mask,use_cache=True).last_hidden_state[:,-1])[0]
                target=torch.from_numpy(outputs[2]).to(self.device)
                slots=[v for v in record['candidate_token_ids'] if v is not None]
                for name,z in (('original_training_no_cache_T3',native),('cached_prefill_T3',cached)):
                    if not bool(torch.isfinite(z).all()):raise ValueError('nonfinite control')
                    checks[name]=dict(exact=bool(torch.equal(z,target)),max_abs_error=float((z-target).abs().max()),
                        full_top1_equal=bool(z.argmax()==target.argmax()),label_top1_equal=bool(z[slots].argmax()==target[slots].argmax()))
        if [k for b,k in trace if b=='shared']!=list(config.SCHEDULE) or gates!=[25,37,49] or len(trace)!=70:
            raise ValueError('49 shared blocks/three gates/70 formal block contract differs')
        for t in (1,2,3):
            if [k for b,k in trace if b=='T'+str(t)]!=list(range(26,33)):raise ValueError('complete coda differs')
        self.verify()
        audit=dict(shared_blocks=49,coda_blocks=21,total_formal_blocks=70,gates_after=[25,37,49],
            final_norm_calls=3,head_calls=3,anchors='H1_H2_H3_post_gate',full_sequence_coda=True,
            controls=checks,numeric_control_policy='diagnostic_only_no_thresholds',
            scientific_status='READY' if all(v['full_top1_equal'] and v['label_top1_equal'] for v in checks.values()) else 'REVIEW_REQUIRED')
        return np.stack(outputs),audit
