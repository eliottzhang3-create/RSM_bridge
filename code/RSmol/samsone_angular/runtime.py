"""Read-only hooks on original thirty blocks; capture actual INPUT boundaries."""
import torch
from samsone_analysis.runtime import Runtime as NativeRuntime, decision
from samsone_stage1 import runtime as native


def load(args, device='cuda:0'):
    instance, audit = native.construct(args, device=device, dtype='bfloat16')
    rt = Runtime(instance)
    if len(rt.original) != 30 or rt.lm.config.hidden_size != 576:
        raise ValueError('original thirty-layer width576 checkpoint required')
    return rt, audit


class Runtime(NativeRuntime):
    def boundaries(self, value):
        captured=[]; order=[]; handles=[]; norm_calls=[]
        shape=value['prefix'].shape
        def before(index):
            def hook(_module, args, kwargs):
                h=args[0] if args else kwargs['hidden_states']
                if h.shape != shape or h.dtype != self.dtype or not bool(torch.isfinite(h).all()):
                    raise ValueError('physical layer input shape/dtype/values differ')
                captured.append(h[0,-1].detach().cpu().clone()); order.append(index)
            return hook
        def after_last(_module,_args,output):
            h=output[0] if isinstance(output,tuple) else output
            captured.append(h[0,-1].detach().cpu().clone())
        def before_norm(_module,args):
            norm_calls.append(args[0][0,-1].detach().cpu().clone())
        for i,layer in enumerate(self.original,1):
            handles.append(layer.register_forward_pre_hook(before(i),with_kwargs=True))
        handles.append(self.original[-1].register_forward_hook(after_last))
        handles.append(self.lm.model.norm.register_forward_pre_hook(before_norm))
        try:
            logits,_=super().forward(value)
            if order != list(range(1,31)) or len(captured)!=31 or len(norm_calls)!=1:
                raise ValueError('raw boundary traversal or final norm count differs')
            states=torch.stack(captured)
            if (states.dtype != torch.bfloat16 or not torch.equal(states[0],value['prefix'][0,-1])
                    or not torch.equal(states[-1],norm_calls[0])):
                raise ValueError('h0 or h30 differs from actual input/pre-final-norm boundary')
            return logits,states
        finally:
            for h in handles:h.remove()

    def controls_boundaries(self, value):
        base,_=super().forward(value)
        cached,_=super().forward(value,use_cache=True)
        observed,states=self.boundaries(value);again,repeat=self.boundaries(value)
        if not (torch.equal(base,cached) and torch.equal(base,observed) and
                torch.equal(observed,again) and torch.equal(states,repeat)):
            raise ValueError('read-only boundary capture/cache/recapture controls failed')
        return dict(status='PASS',capture_logits_equal=True,cache_prefill_equal=True,
                    recapture_equal=True,h0_equals_native_embedding=True,h30_equals_final_norm_input=True,
                    boundaries=31,resident_dtype=str(self.dtype),capture_dtype=str(states.dtype))
