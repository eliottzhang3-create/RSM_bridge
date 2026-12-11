"""Matched-waveform silence and one-shot, same-depth Audio50 restoration before gate entry."""
import copy
import hashlib
from samsone356m_mmar_option_gate.runtime import Runtime as ParentRuntime
from samsone356m_attention_knockout.runtime import state_digest
from . import config


def construct(a,device='cpu'):
    from samsone356m_s2_concat_gate_eval.runtime import construct as restored
    instance,audit=restored(a,device=device,dtype='float32');engine=Runtime(instance)
    audit.update(text_config=engine.lm.config.to_dict(),state_sha256=state_digest(instance.model),attention_backend='sdpa')
    return engine,audit


def replace_rows(recipient,donor,positions):
    import torch
    if (recipient.shape!=donor.shape or recipient.ndim!=3 or recipient.shape[0]!=1 or recipient.dtype!=torch.float32
            or donor.dtype!=recipient.dtype or donor.device!=recipient.device or not positions
            or len(set(positions))!=len(positions) or any(type(i) is not int or not 0<=i<recipient.shape[1] for i in positions)):
        raise ValueError('invalid same-depth state replacement')
    h=recipient.clone();h[:,positions,:]=donor[:,positions,:]
    if not bool(torch.isfinite(h).all()):raise ValueError('nonfinite patched state')
    return h


def state_comparison(h,silent,normal,positions):
    a,b,c=(v[:,positions,:].double() for v in (h,silent,normal));dn=float((a-b).norm());gap=float((b-c).norm())
    na,nb,nc=(float(v.norm()) for v in (a,b,c))
    return dict(tokens=len(positions),rms=float(a.square().mean().sqrt()),silent_norm=nb,normal_norm=nc,
        delta_to_silent_norm=dn,relative_delta_to_silent=dn/nb if nb else None,
        cosine_to_silent=float((a*b).sum()/(na*nb)) if na and nb else None,
        distance_to_normal_norm=float((a-c).norm()),
        normal_distance_over_silent_normal_gap=float((a-c).norm())/gap if gap else None)


class Runtime(ParentRuntime):
    def prefix(self,a,record,silence=False):
        import torch
        observed={}
        def waveform(_module,args):
            x,mask=args
            if (x.shape!=(1,480000) or x.dtype!=torch.float32 or mask.shape!=x.shape
                    or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(mask).all())):
                raise ValueError('unexpected native post-crop waveform/mask')
            if observed:raise ValueError('one waveform preparation per question/mode required')
            m=mask.detach().cpu().contiguous().clone()
            observed.update(mask=m,audit=dict(samples=480000,channels=1,valid_samples=int(mask.sum()),mask_dtype=str(mask.dtype),
                mask_sha256=hashlib.sha256(m.numpy().tobytes()).hexdigest(),waveform_zeroed=silence))
            if silence:return torch.zeros_like(x),mask
        handle=self.instance.feature_extractor.register_forward_pre_hook(waveform)
        try:value=super().prefix(a,record)
        finally:handle.remove()
        if not observed:raise ValueError('waveform observation missing')
        return dict(value,frontend_mask=observed['mask'],frontend=observed['audit'])

    def prefix_pair(self,a,record):
        import torch
        normal=self.prefix(a,record);silent=self.prefix(a,record,silence=True)
        nm,sm=normal.pop('frontend_mask'),silent.pop('frontend_mask')
        other=[0,51,*range(52,record['readout']+1)]
        if (not torch.equal(nm,sm) or not torch.equal(normal['attention_mask'],silent['attention_mask'])
                or not torch.equal(normal['inputs_embeds'][:,other],silent['inputs_embeds'][:,other])):
            raise ValueError('normal/silence changed mask, SEP or text input embeddings')
        return normal,silent,dict(normal=normal['frontend'],silent=silent['frontend'],same_waveform_mask=True,
            same_non_audio_input_embeddings=True,normal_audio_encodes=1,silent_audio_encodes=1)

    def _coda(self,h,prepared,trace):
        import torch
        for k in range(26,33):h=self._block(h,k,prepared);trace.append(k)
        z=self.lm.lm_head(self.decoder.norm(h)[:,-1])[0]
        if z.shape!=(config.VOCAB,) or z.dtype!=torch.float32 or not bool(torch.isfinite(z).all()):raise ValueError('invalid full FP32 logits')
        return z.detach().cpu().numpy().copy()

    def _core(self,h,t,prepared,record,trace):
        import torch
        previous=h # The recipient entry already includes the Audio patch.
        for k in range(14,26):h=self._block(h,k,prepared);trace.append(k)
        h,g=self._gate(h,previous)
        if h.shape!=previous.shape or not bool(torch.isfinite(h).all() and torch.isfinite(g).all()):raise ValueError('invalid learned gate')
        return h,dict(pass_index=t,logical_gate_after=13+12*t,previous_source='current_pass_entry',
            audio_gate_mean=float(g[:,1:51].mean()),options_gate_mean=float(g[:,record['option_union']].mean()),
            readout_gate_mean=float(g[:,-1].mean()))

    def original(self,prepared,record,condition=None,donor=None):
        """Training forward: patch layer13/gate output, before its next previous is saved."""
        import torch
        from samsone356m_s2_l14_25x3_concat_gate.recurrent import RecurrentDecoder
        ref=copy.copy(self.decoder);ref.__class__=RecurrentDecoder
        ref.config=copy.deepcopy(self.decoder.config);ref.config.use_cache=False
        handles=[];seen=[];patches=[]
        def patch(h):
            patches.append(1);return replace_rows(h,donor['states'][condition['entry']],list(range(1,51)))
        def gate(_m,args,out):
            t=len(seen)+1;seen.append(t)
            return patch(out) if condition is not None and condition['entry']==t else None
        handles.append(ref.shared_gate.register_forward_hook(gate))
        if condition is not None and condition['entry']==0:
            handles.append(ref.layers[12].register_forward_hook(lambda _m,_args,out:patch(out)))
        try:
            z=self.lm.lm_head(ref(inputs_embeds=prepared['x'],attention_mask=prepared['mask'],use_cache=False).last_hidden_state[:,-1])[0]
        finally:
            for handle in handles:handle.remove()
        if seen!=[1,2,3] or len(patches)!=int(condition is not None) or not bool(torch.isfinite(z).all()):raise ValueError('original forward/control coverage differs')
        return z.detach().cpu().numpy().copy()

    @staticmethod
    def compare(z,wanted,record):
        import numpy as np
        ids=[i for i in record['candidate_token_ids'] if i is not None]
        return dict(exact=bool(np.array_equal(z,wanted)),max_abs_error=float(np.abs(z.astype(float)-wanted.astype(float)).max()),
            full_top1_equal=bool(z.argmax()==wanted.argmax()),label_top1_equal=bool(z[ids].argmax()==wanted[ids].argmax()))

    def clean(self,value,record,controls=False):
        import torch
        import numpy as np
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            prepared=self.prepare(value,record);h=prepared['H0'];states={0:h};trace=list(range(1,14));gates=[]
            for t in (1,2,3):
                h,g=self._core(h,t,prepared,record,trace);states[t]=h;gates.append(g)
            z=np.stack([self._coda(states[t],prepared,trace) for t in (1,2,3)])
            checks={'original_training_T3':self.compare(self.original(prepared,record),z[2],record)} if controls else {}
        if trace!=list(range(1,14))+list(range(14,26))*3+list(range(26,33))*3:raise ValueError('baseline 70-block schedule differs')
        self.verify()
        return dict(logits=z,states=states,context=prepared,audit=dict(formal_blocks=70,core_blocks=36,front_blocks=13,coda_blocks=21,
            final_norm_calls=3,head_calls=3,gate_audits=gates,controls=checks,scientific_status=self.scientific_status(checks)))

    @staticmethod
    def scientific_status(checks):
        return 'READY' if all(v['full_top1_equal'] and v['label_top1_equal'] for v in checks.values()) else 'REVIEW_REQUIRED'

    def _branch(self,normal,silent,record,condition,full_state=False):
        import torch
        import numpy as np
        if condition not in config.conditions():raise ValueError('unregistered audio restoration condition')
        t0=condition['entry'];recipient=silent['states'][t0];donor=normal['states'][t0]
        positions=list(range(recipient.shape[1])) if full_state else list(range(1,51))
        h=replace_rows(recipient,donor,positions);other=[i for i in range(h.shape[1]) if i not in positions]
        if not torch.equal(h[:,positions],donor[:,positions]) or not torch.equal(h[:,other],recipient[:,other]):raise ValueError('replacement scope changed')
        entry=dict(anchor='H'+str(t0),logical_before=condition['logical_before'],positions=positions,
            patch_scope='all_positions_numeric_control' if full_state else 'Audio50_only',donor_rows_exact=True,nonpatched_rows_exact=True,
            gate_previous_includes_patch=True,one_time_patch=True)
        states={t0:h} if t0==3 else {};trace=[];gates=[];prepared=silent['context']
        for t in range(condition['start_pass'],4):
            h,g=self._core(h,t,prepared,record,trace);states[t]=h;gates.append(g)
        output=[];state_rows={}
        for e in condition['exits']:
            j=int(e[1:]);h=states[j];output.append(self._coda(h,prepared,trace))
            state_rows[e]={name:state_comparison(h,silent['states'][j],normal['states'][j],p) for name,p in (
                ('options',record['option_union']),('answer_readout',[record['readout']]),('audio',list(range(1,51))))}
            audio=h[:,1:51];wanted=normal['states'][j][:,1:51]
            state_rows[e]['audio_matches_donor']=dict(exact=bool(torch.equal(audio,wanted)),max_abs_error=float((audio-wanted).abs().max()))
        expected=list(range(14,26))*(4-condition['start_pass'])+list(range(26,33))*len(condition['exits'])
        if trace!=expected or len(trace)!=condition['formal_blocks']:raise ValueError('restoration core/coda trace differs')
        return np.stack(output),dict(formal_blocks=len(trace),core_blocks=condition['core_blocks'],front_blocks=0,coda_blocks=condition['coda_blocks'],
            final_norm_calls=len(output),head_calls=len(output),entry=entry,gate_audits=gates,state_comparisons=state_rows)

    def restore(self,normal,silent,record,condition,controls=False):
        import torch
        checks={}
        with torch.inference_mode(),torch.autocast(device_type=self.device.type,enabled=False):
            z,audit=self._branch(normal,silent,record,condition)
            if controls:
                checks['original_training_T3']=self.compare(self.original(silent['context'],record,condition,normal),z[-1],record)
                self_z,_=self._branch(silent,silent,record,condition)
                full_z,_=self._branch(normal,silent,record,condition,full_state=True)
                for i,e in enumerate(condition['exits']):
                    j=int(e[1:])-1
                    checks['self_patch_'+e]=self.compare(self_z[i],silent['logits'][j],record)
                    checks['full_state_patch_'+e]=self.compare(full_z[i],normal['logits'][j],record)
        self.verify();audit.update(controls=checks,scientific_status=self.scientific_status(checks))
        return z,audit
