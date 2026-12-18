"""Read-only hooks: capture the real native pass without replacing forward."""
from . import config


class NativeObserver:
    def __init__(self, lm, family):
        self.lm, self.family = lm, family
        self.trace, self.handles, self.tensors = [], [], {}
        self.routes, self.queries = {}, {}
        self.first_middle = {}
        self.layer_rms, self.paired_cosine, self.paired_relative_change = [], {}, {}

    def __enter__(self):
        import torch
        import torch.nn.functional as F
        for physical, layer in enumerate(self.lm.model.layers):
            def before(module, args, kwargs, physical=physical):
                hidden = args[0] if args else kwargs['hidden_states']
                index = len(self.trace)
                self.trace.append(physical)
                if index == 0:
                    self.tensors['embedding'] = hidden.detach().clone()
                if index in (5, 15):
                    self.tensors['H0' if index == 5 else 'H1'] = hidden.detach().clone()
                if index == 25:
                    self.tensors['final_read'] = hidden.detach().clone()

            def after(module, args, output, physical=physical):
                hidden = output[0] if isinstance(output, tuple) else output
                index = len(self.trace)-1
                self.layer_rms.append(hidden.detach().square().mean(dim=-1).sqrt().cpu()[0])
                if index in (4, 14, 24, 29):
                    self.tensors[{4: 'prefix', 14: 'loop1', 24: 'loop2', 29: 'coda'}[index]] = hidden.detach().clone()
                if 5 <= index < 15:
                    self.first_middle[physical] = hidden.detach().clone()
                elif 15 <= index < 25:
                    first = self.first_middle.pop(physical)
                    left, right = first.float(), hidden.detach().float()
                    denominator = left.norm(dim=-1)*right.norm(dim=-1)
                    cos = (left*right).sum(dim=-1)/denominator.clamp_min(1e-30)
                    cos = cos.masked_fill(denominator == 0, float('nan'))
                    scale = left.square().mean(dim=-1).sqrt()
                    delta = (right-left).square().mean(dim=-1).sqrt()/scale.clamp_min(1e-30)
                    self.paired_cosine[physical] = cos.cpu()[0]
                    self.paired_relative_change[physical] = delta.masked_fill(scale == 0, float('nan')).cpu()[0]
            self.handles.append(layer.register_forward_pre_hook(before, with_kwargs=True))
            self.handles.append(layer.register_forward_hook(after))
        if self.family == 'mesh':
            for direction, routers in (('write', self.lm.model.write_routers), ('read', self.lm.model.read_routers)):
                for stage, router in enumerate(routers):
                    def route_hook(module, args, output, stage=stage, direction=direction):
                        key = (stage, direction)
                        if key in self.routes:
                            raise ValueError('router executed more than once in one native forward')
                        self.routes[key] = F.softmax(output.detach().float(), dim=-1).to(args[0].dtype)
                        self.queries[key] = args[0].detach().clone()
                    self.handles.append(router.register_forward_hook(route_hook))
        return self

    def __exit__(self, *_args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def validate(self):
        import torch
        expected = list(range(15))+list(range(5, 15))+list(range(15, 20))
        if self.trace != expected or len(self.layer_rms) != 30 or self.first_middle:
            raise ValueError(f'actual native schedule differs: {self.trace}')
        if self.family == 'mesh':
            for phase, query_name in enumerate(('prefix', 'H0', 'H1')):
                for direction in ('write', 'read'):
                    if not torch.equal(self.queries[phase, direction], self.tensors[query_name]):
                        raise ValueError('router query is not native prefix/H0/H1')
            if len(self.routes) != 6:
                raise ValueError('missing native MeSH route pair')
