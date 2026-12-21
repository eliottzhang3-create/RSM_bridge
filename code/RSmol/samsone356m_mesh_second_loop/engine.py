"""Shared first-loop boundary, post-read region edits, second-loop edge knockouts."""
import contextlib
from collections import Counter
import torch
from samsone356m_mesh_mmar_analysis.engine import Engine as Original, comparison_diagnostic
from samsone356m_mesh_mmar_analysis import metrics
from . import config

class Engine(Original):
    def __init__(self,instance):
        super().__init__(instance,'mesh')

    def boundary(self,prefix):
        h=prefix*self.valid
        memory=torch.stack([h,*[torch.zeros_like(h) for _ in range(4)]],1)
        pre=self.blocks(h,range(13))
        wp=self.route('write_pre',pre); rp=self.route('read_pre',pre)
        memory=self.write(memory,pre,wp)
        q0=self.read(memory,rp)*self.valid
        v0=self.blocks(q0,range(13,28))
        w0=self.route('write_0',q0); r0=self.route('read_0',q0)
        memory=self.write(memory,v0,w0)
        q2=self.read(memory,r0)*self.valid
        w2=self.route('write_1',q2); rf=self.route('read_final',q2)
        return dict(memory=memory,query=q2,write=w2,read=rf,
            early=self.read(memory,rf)*self.valid,
            routers=torch.stack([wp[0],rp[0],w0[0],r0[0],w2[0],rf[0]]))

    def second(self,b):
        value=self.blocks(b['query'],range(13,28))
        return self.read(self.write(b['memory'],value,b['write']),b['read'])*self.valid,value

    def knockout_mask(self,regions,query_region,key_region):
        n=len(regions)
        causal=torch.ones(n,n,dtype=torch.bool,device=self.valid.device).tril()
        q=torch.tensor([r==query_region for r in regions],device=self.valid.device)
        k=torch.tensor([r==key_region for r in regions],device=self.valid.device)
        edges=q[:,None]&k[None,:]&causal
        if not bool(edges.any()): raise ValueError('knockout has no originally allowed causal edge')
        allowed=causal&~edges
        if not bool(allowed.any(-1).all()): raise ValueError('empty attention row')
        mask=torch.zeros((1,1,n,n),dtype=torch.float32,device=self.valid.device)
        mask.masked_fill_(~allowed[None,None],-torch.inf)
        return mask,dict(query_region=query_region,key_region=key_region,
            query_tokens=int(q.sum()),key_tokens=int(k.sum()),blocked_causal_edges=int(edges.sum()),
            all_rows_nonempty=True,all_heads=True,layers=list(range(13,28)),loop=1)

    @contextlib.contextmanager
    def altered_attention(self,mask):
        previous=self.causal
        try:
            self.causal=mask
            yield
        finally: self.causal=previous

    def collect(self,prefix,mask,row,description,extended=True,verify=False):
        self.prepare(prefix,mask)
        regions=description['intervention_regions']
        if len(regions)!=prefix.shape[1]: raise ValueError('region length differs')
        decisions={}; diagnostics={}; summaries={}
        def finish(name,h,layers,routers):
            self.start()
            logits=self.coda(h)
            self.checked(range(28,32),[],1)
            result=metrics.decision(logits,row,description['candidate_ids'])
            result['trajectory']=dict(branch_block_calls=len(layers)+4,
                branch_layers=[*layers,*range(28,32)],routers=list(routers),
                coda_all_positions=True,final_norm_calls=1,cache_slots=0)
            decisions[name]=result
            return logits
        with self.observed(),torch.inference_mode(),torch.autocast(device_type=prefix.device.type,enabled=False):
            self.start(); b=self.boundary(prefix)
            self.checked([*range(13),*range(13,28)],['write_pre','read_pre','write_0','read_0','write_1','read_final'],0)
            self.start(); full,value=self.second(b)
            self.checked(range(13,28),[],0)
            zfull=finish('full',full,range(13,28),[])
            zearly=finish('early',b['early'],[],[])
            delta=full-b['early']
            overlap=(b['write']*b['read']).sum(-1)
            diagnostics['delta_identity']=comparison_diagnostic(delta,overlap[:,:,None]*value)
            if verify:
                native=self.native_logits(prefix,mask)
                diagnostics['native_full']=dict(comparison_diagnostic(zfull,native),argmax_equal=int(zfull.argmax())==int(native.argmax()))
                n=prefix.shape[1]
                explicit=torch.zeros((1,1,n,n),dtype=torch.float32,device=prefix.device)
                explicit.masked_fill_(torch.ones(n,n,dtype=torch.bool,device=prefix.device).triu(1)[None,None],-torch.inf)
                with self.altered_attention(explicit): control,_=self.second(b)
                control_logits=self.coda(control)
                diagnostics['explicit_causal_control']=dict(comparison_diagnostic(control_logits,zfull),argmax_equal=int(control_logits.argmax())==int(zfull.argmax()))
                for label,h,reference in [('zero',b['early']+torch.zeros_like(delta),zearly),('one',b['early']+delta,zfull)]:
                    endpoint_logits=self.coda(h)
                    diagnostics['endpoint_'+label]=dict(comparison_diagnostic(endpoint_logits,reference),argmax_equal=int(endpoint_logits.argmax())==int(reference.argmax()))
            if extended:
                for region in config.REGIONS:
                    selected=torch.tensor([r==region for r in regions],device=prefix.device)
                    keep=(~selected)[None,:,None]
                    changed=torch.where(keep,full,b['early'])
                    # Selecting the two existing tensors avoids cancellation in H_E+M*delta.
                    finish('drop_'+region,changed,[],[])
                    d=delta[:,selected].double(); anchor=b['early'][:,selected].double()
                    indices=selected.nonzero().flatten()
                    summaries[region]=dict(tokens=int(selected.sum()),delta_l2=float(d.norm()),
                        early_l2=float(anchor.norm()),relative_l2=float(d.norm()/anchor.norm().clamp_min(1e-300)),
                        mean_token_delta_norm=float(d.norm(dim=-1).mean()),
                        mean_overlap=float(overlap[:,selected].double().mean()),
                        router_mean=b['routers'][:,indices].double().mean(1).cpu().tolist(),
                        base_token_counts=dict(Counter(br for rr,br in zip(regions,description['base_regions']) if rr==region)))
                for name,(qr,kr) in config.KNOCKOUTS.items():
                    altered,audit=self.knockout_mask(regions,qr,kr)
                    self.start()
                    with self.altered_attention(altered): changed,_=self.second(b)
                    self.checked(range(13,28),[],0)
                    finish('attn_'+name,changed,range(13,28),[])
                    diagnostics['attn_'+name]=audit
            diagnostics['numerical_gate']='record_only_no_atol_rtol_gate; finite_and_structure_checked'
        expected=set(config.CLEAN if extended else ('full','early'))
        if set(decisions)!=expected: raise ValueError('decision inventory differs')
        self.unchanged_objects()
        return decisions,dict(validation=diagnostics,regions=summaries,
            shared_boundary_blocks=28,normal_second_loop_blocks=15,full_effective_blocks=47,early_effective_blocks=32)
