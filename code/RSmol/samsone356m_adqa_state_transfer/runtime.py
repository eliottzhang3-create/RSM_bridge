"""Clean post-block anchors and exact-row replacement followed by Full's real suffix."""
import copy
import importlib
from samsone356m_loop_adqa_mmar_analysis.runtime import Runtime as PublicPrefix
from samsone356m_attention_knockout.runtime import state_digest
from . import config,inputs


def construct(a,model,device='cpu'):
    args=copy.copy(a);args.model=config.MODELS[model]['key'];args.checkpoint=config.checkpoint(model)
    instance,audit=importlib.import_module(config.MODELS[model]['backend']).construct(args,device=device,dtype='float32')
    engine=Runtime(instance,model)
    audit.update(text_config=engine.lm.config.to_dict(),state_sha256=state_digest(instance.model),attention_backend='sdpa')
    return engine,audit


def patch_rows(recipient,donor,positions):
    import torch
    if (recipient.shape!=donor.shape or recipient.ndim!=3 or recipient.shape[0]!=1 or recipient.dtype!=torch.float32
            or donor.dtype!=recipient.dtype or donor.device!=recipient.device or not positions
            or len(set(positions))!=len(positions) or any(type(i) is not int or not 0<=i<recipient.shape[1] for i in positions)):
        raise ValueError('invalid aligned postblock tensors/indices')
    out=recipient.clone();out[:,positions,:]=donor[:,positions,:]
    if not bool(torch.isfinite(out).all()):raise ValueError('nonfinite patched state')
    return out


class Runtime(PublicPrefix):
    def __init__(self,instance,model):
        super().__init__(instance,model)
        self.lm.set_attn_implementation('sdpa')

    def prefix(self,a,record):
        description=dict(prompt=record['prompt'],token_ids=record['prompt_ids'],regions=[None]*(record['readout']+1))
        return self.capture(inputs.data.audio_path(a,record),description)

    def context(self,value):
        import torch
        from transformers.models.llama.modeling_llama import create_causal_mask
        x=value['inputs_embeds'];mask=value['attention_mask']
        if x.dtype!=torch.float32 or x.shape[0]!=1 or not bool((mask==1).all()):raise ValueError('invalid full sequence prefix')
        positions=torch.arange(x.shape[1],device=x.device);ids=positions[None,:]
        causal=create_causal_mask(config=self.decoder.config,input_embeds=x,attention_mask=mask,
            cache_position=positions,past_key_values=None,position_ids=ids)
        return dict(attention_mask=causal,position_ids=ids,past_key_value=None,cache_position=positions,
                    position_embeddings=self.decoder.rotary_emb(x,ids))

    def head(self,h):
        import torch
        z=self.lm.lm_head(self.decoder.norm(h)[:,-1])[0]
        if z.ndim!=1 or z.dtype!=torch.float32 or not bool(torch.isfinite(z).all()):raise ValueError('invalid final logits')
        return z

    def clean(self,value):
        import torch
        anchors={};trace=[];gates=[]
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            ctx=self.context(value);h=value['inputs_embeds']
            def block(k,t):
                nonlocal h
                h=self.decoder.layers[k-1](h,**ctx);trace.append(k)
                if k in config.LAYERS:
                    if h.dtype!=torch.float32 or not bool(torch.isfinite(h).all()):raise ValueError('invalid anchor')
                    anchors[(t,k)]=h.clone()
            for k in range(1,14):block(k,0)
            if self.model=='loop':
                for t in (1,2,3):
                    previous=h
                    for k in config.LAYERS:block(k,t)
                    # Anchor k25 above is C_t, BEFORE this trained gate.
                    h=self.decoder.shared_gate(h,previous);gates.append(len(trace))
            else:
                for k in config.LAYERS:block(k,0)
            for k in range(26,33):block(k,0)
            z=self.head(h)
        if trace!=(list(config.SCHEDULE) if self.model=='loop' else list(range(1,33))):raise ValueError('clean block schedule differs')
        if gates!=([25,37,49] if self.model=='loop' else []):raise ValueError('gate schedule differs')
        self.verify()
        return dict(logits=z,anchors=anchors,context=ctx,trace=trace,gates=gates)

    def continue_from(self,state,k,context):
        import torch
        if self.model!='full' or k not in config.LAYERS:raise ValueError('only Full32 suffix is a recipient')
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            h=state
            for j in range(k+1,33):h=self.decoder.layers[j-1](h,**context)
            return self.head(h)

    def transplant(self,full,donor,record,condition):
        import torch
        if condition not in config.conditions():raise ValueError('unregistered patch condition')
        t,k,r=condition['donor_pass'],condition['physical_layer'],condition['region']
        recipient=full['anchors'][(0,k)];source=donor['anchors'][(t,k)];positions=record['regions'][r]
        with torch.inference_mode():
            patched=patch_rows(recipient,source,positions)
            a,b=recipient[:,positions,:].double(),source[:,positions,:].double()
            an,bn=float(a.norm()),float(b.norm());dn=float((b-a).norm())
            cosine=float((a*b).sum()/(a.norm()*b.norm())) if an and bn else None
            z=self.continue_from(patched,k,full['context'])
        return z,dict(donor_pass=t,donor_logical_layer=k+12*(t-1),physical_layer=k,region=r,
            positions=positions,patched_positions=len(positions),recipient_suffix=list(range(k+1,33)),final_norm_calls=1,
            capture='post_complete_block_before_gate',recipient_norm=an,donor_norm=bn,delta_norm=dn,
            relative_delta=dn/an if an else None,cosine=cosine)

    def reference(self,value):
        import torch
        decoder=self.decoder
        if self.model=='loop':
            from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
            decoder=copy.copy(decoder);decoder.__class__=RecurrentDecoder
            decoder.config=copy.deepcopy(decoder.config);decoder.config.use_cache=False
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            return self.lm.lm_head(decoder(inputs_embeds=value['inputs_embeds'],attention_mask=value['attention_mask'],
                use_cache=False).last_hidden_state[:,-1])[0]


def controls(full_engine,loop_engine,fv,lv,full,donor,record):
    import torch
    diagnostics={};slots=[v for v in record['candidate_token_ids'] if v is not None]
    def save(name,z,reference):
        if not bool(torch.isfinite(z).all()):raise ValueError('nonfinite numerical control')
        diagnostics[name]=dict(exact=bool(torch.equal(z,reference)),max_abs_error=float((z-reference).abs().max()),
            full_top1_equal=bool(z.argmax()==reference.argmax()),label_top1_equal=bool(z[slots].argmax()==reference[slots].argmax()))
    save('Full_native_forward',full_engine.reference(fv),full['logits'])
    save('Loop_training_forward',loop_engine.reference(lv),donor['logits'])
    for k in config.LAYERS:
        # Identity donor from Full itself verifies each suffix boundary.
        save(f'Full_self_L{k}',full_engine.continue_from(patch_rows(full['anchors'][(0,k)],full['anchors'][(0,k)],
            record['regions']['options']),k,full['context']),full['logits'])
    save('Full_repeat',full_engine.clean(fv)['logits'],full['logits'])
    return dict(status='PASS',numeric_control_policy='diagnostic_only_no_thresholds',diagnostics=diagnostics,
        scientific_status='READY' if all(v['label_top1_equal'] and v['full_top1_equal'] for v in diagnostics.values()) else 'REVIEW_REQUIRED')
