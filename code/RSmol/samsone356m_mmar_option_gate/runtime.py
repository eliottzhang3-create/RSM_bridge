"""Shared native front; fresh core/gates per arm; selective post-sigmoid Options bypass."""
import copy
from pathlib import Path
from samsone356m_adqa_logit_decomposition.runtime import Runtime as ParentRuntime
from samsone356m_attention_knockout.runtime import state_digest
from . import config


def construct(a,device='cpu'):
    from samsone356m_s2_concat_gate_eval.runtime import construct as restored
    instance,audit=restored(a,device=device,dtype='float32');engine=Runtime(instance)
    audit.update(text_config=engine.lm.config.to_dict(),state_sha256=state_digest(instance.model),attention_backend='sdpa')
    return engine,audit


class Runtime(ParentRuntime):
    def prefix(self,a,record):
        path=Path(record['audio']['path']).resolve();root=a.audio_root.resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size<=0:raise ValueError('invalid audio path')
        return self.capture(str(path),dict(prompt=record['prompt'],token_ids=record['prompt_ids'],regions=[None]*(record['readout']+1)))

    def _block(self,h,k,prepared):
        import torch
        h=self.decoder.layers[k-1](h,attention_mask=prepared['causal'],position_ids=prepared['ids'],
            past_key_value=None,cache_position=prepared['positions'],position_embeddings=prepared['rope'])
        if h.shape!=prepared['x'].shape or h.dtype!=torch.float32 or not bool(torch.isfinite(h).all()):raise ValueError('invalid FP32 block state')
        return h

    def prepare(self,value,record):
        import torch
        from transformers.models.llama.modeling_llama import create_causal_mask
        x,mask=value['inputs_embeds'],value['attention_mask']
        if (x.shape!=(1,record['readout']+1,self.lm.config.hidden_size) or x.dtype!=torch.float32
                or not bool(torch.isfinite(x).all()) or mask.shape!=x.shape[:2] or not bool((mask==1).all())):
            raise ValueError('full native FP32 prefix required')
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            positions=torch.arange(x.shape[1],device=x.device);ids=positions[None,:]
            prepared=dict(x=x,mask=mask,positions=positions,ids=ids,
                causal=create_causal_mask(config=self.decoder.config,input_embeds=x,attention_mask=mask,
                    cache_position=positions,past_key_values=None,position_ids=ids),rope=self.decoder.rotary_emb(x,ids))
            h=x
            for k in range(1,14):h=self._block(h,k,prepared)
            prepared['H0']=h
        return prepared

    def reference(self,prepared,record,condition,target):
        """Original training forward, independently intervened via temporary gate output hook."""
        import torch
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
        ref=copy.copy(self.decoder);ref.__class__=RecurrentDecoder
        ref.config=copy.deepcopy(self.decoder.config);ref.config.use_cache=False
        calls=[];options=torch.tensor(record['option_union'],device=self.device)
        def clamp(_module,args,out):
            t=len(calls)+1;calls.append(t)
            if t not in condition['kept_updates']:
                out=out.clone();out[:,options,:]=args[1][:,options,:]
            return out
        handle=ref.shared_gate.register_forward_hook(clamp)
        try:
            z=self.lm.lm_head(ref(inputs_embeds=prepared['x'],attention_mask=prepared['mask'],use_cache=False).last_hidden_state[:,-1])[0]
        finally:handle.remove()
        if calls!=[1,2,3] or not bool(torch.isfinite(z).all()):raise ValueError('original training reference failed')
        wanted=torch.from_numpy(target).to(self.device);slots=[i for i in record['candidate_token_ids'] if i is not None]
        return dict(original_training_no_cache_T3=dict(exact=bool(torch.equal(z,wanted)),max_abs_error=float((z-wanted).abs().max()),
            full_top1_equal=bool(z.argmax()==wanted.argmax()),label_top1_equal=bool(z[slots].argmax()==wanted[slots].argmax())))

    def extract(self,prepared,record,condition,controls=False):
        import torch
        import numpy as np
        if condition not in config.conditions():raise ValueError('unregistered retained-update condition')
        options=torch.tensor(record['option_union'],device=self.device)
        nonoptions=torch.ones(prepared['x'].shape[1],device=self.device,dtype=torch.bool);nonoptions[options]=False
        if not len(options) or len(options.unique())!=len(options) or int(options.min())<52 or int(options.max())>=record['readout']:
            raise ValueError('invalid Options/readout separation')
        traces=[];gate_audits=[];outputs=[];anchors=[]
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            h=prepared['H0'].clone()
            for t in (1,2,3):
                previous=h
                for k in range(14,26):h=self._block(h,k,prepared);traces.append(('core',k))
                candidate=h;natural,g=self._gate(candidate,previous);kept=t in condition['kept_updates']
                if (g.shape!=h.shape or g.dtype!=torch.float32 or not bool(torch.isfinite(g).all())
                        or not bool(torch.isfinite(natural).all())):raise ValueError('invalid natural gate')
                h=natural if kept else natural.clone()
                if not kept:h[:,options,:]=previous[:,options,:]
                if not torch.equal(h[:,nonoptions,:],natural[:,nonoptions,:]):raise ValueError('non-Options gate changed')
                if not kept and not torch.equal(h[:,options,:],previous[:,options,:]):raise ValueError('Options bypass failed')
                p=previous[:,options,:].double();c=candidate[:,options,:].double();f=h[:,options,:].double()
                norm=float(p.norm());delta=float((f-p).norm());raw=g[:,options,:]
                gate_audits.append(dict(pass_index=t,logical_gate_after=13+12*t,kept=kept,option_tokens=len(options),
                    raw_options_gate_mean=float(raw.mean()),raw_options_gate_min=float(raw.min()),raw_options_gate_max=float(raw.max()),
                    effective_options_gate_mean=float(raw.mean()) if kept else 0.,
                    options_previous_norm=norm,options_candidate_delta_norm=float((c-p).norm()),options_actual_delta_norm=delta,
                    options_relative_update=delta/norm if norm else None,
                    bypass_exact=True if not kept else None,nonoptions_equal_natural=True))
                anchors.append(h)
            for t,h in enumerate(anchors,1):
                for k in range(26,33):h=self._block(h,k,prepared);traces.append(('T'+str(t),k))
                z=self.lm.lm_head(self.decoder.norm(h)[:,-1])[0]
                if z.shape!=(config.VOCAB,) or z.dtype!=torch.float32 or not bool(torch.isfinite(z).all()):raise ValueError('invalid full vocabulary output')
                outputs.append(z.detach().cpu().numpy().copy())
            checks=self.reference(prepared,record,condition,outputs[2]) if controls else {}
        if ([k for b,k in traces if b=='core']!=list(range(14,26))*3 or len(traces)!=57
                or any([k for b,k in traces if b=='T'+str(t)]!=list(range(26,33)) for t in (1,2,3))):
            raise ValueError('36 core/21 real coda block schedule differs')
        self.verify()
        return np.stack(outputs),dict(core_blocks=36,coda_blocks=21,total_formal_blocks=57,gates_after=[25,37,49],
            final_norm_calls=3,head_calls=3,anchors='H1_H2_H3_post_gate',full_sequence_coda=True,gate_audits=gate_audits,
            controls=checks,numeric_control_policy='diagnostic_only_no_thresholds',
            scientific_status='READY' if all(v['full_top1_equal'] and v['label_top1_equal'] for v in checks.values()) else 'REVIEW_REQUIRED')
