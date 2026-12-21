"""Actual inherited blocks, immutable branch points and complete-sequence coda."""
import contextlib
import torch
from transformers.models.llama.modeling_llama import create_causal_mask
from . import config, metrics


def comparison_diagnostic(actual, expected):
    """Report floating-point disagreement; never impose an arbitrary tolerance.

    Shape and finite-value failures still indicate an invalid computation.
    Casting operands before subtraction measures the already-rounded FP32
    paths accurately; it does not claim to recover their lost precision.
    """
    if actual.shape != expected.shape or not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise ValueError('diagnostic operands must have equal shapes and finite values')
    a,b = actual.detach().double(),expected.detach().double()
    difference = a-b
    denominator = torch.maximum(a.norm(),b.norm()).clamp_min(torch.finfo(torch.float64).tiny)
    return dict(policy='record_only_no_atol_rtol_gate',elements=actual.numel(),
        max_abs=float(difference.abs().max()),mean_abs=float(difference.abs().mean()),
        relative_l2=float(difference.norm()/denominator),
        operand_max_abs=float(torch.maximum(a.abs().max(),b.abs().max())))


class Engine:
    def __init__(self, instance, model):
        self.instance, self.model = instance, model
        self.lm = instance.model.text_model.model
        self.core = self.lm.model
        if (len(self.core.layers) != 32 or (model == 'mesh') != hasattr(self.core, 'routers')
            or self.lm.config.use_cache or self.core.gradient_checkpointing):
            raise ValueError('registered native32/MeSH47 no-cache architecture required')
        self.objects = {n:id(p) for n,p in instance.model.named_parameters()}
        self.events = None

    @contextlib.contextmanager
    def observed(self):
        handles = []
        self.events = dict(layers=[], routers=[], norms=0)
        def norm(*_):
            self.events['norms'] += 1
        try:
            for i, layer in enumerate(self.core.layers):
                handles.append(layer.register_forward_pre_hook(lambda _m,_v,i=i:self.events['layers'].append(i)))
            handles.append(self.core.norm.register_forward_hook(norm))
            if self.model == 'mesh':
                for name, router in self.core.routers.items():
                    handles.append(router.register_forward_pre_hook(lambda _m,_v,n=name:self.events['routers'].append(n)))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def start(self):
        self.events.update(layers=[], routers=[], norms=0)

    def checked(self, layers, routers, norms):
        if self.events != dict(layers=list(layers), routers=list(routers), norms=norms):
            raise ValueError('actual layer/router/final norm trace differs: '+repr(self.events))
        return dict(block_calls=len(layers), layer_trace=list(layers), router_trace=list(routers),
                    final_norm_calls=norms, cache_slots=0, full_sequence_coda=True)

    def prepare(self, prefix, mask):
        if (prefix.ndim != 3 or prefix.shape[0] != 1 or prefix.dtype != torch.float32
            or not bool(torch.isfinite(prefix).all()) or mask.shape != prefix.shape[:2]
            or not bool((mask == 1).all()) or prefix.shape[1]+1 > self.lm.config.max_position_embeddings):
            raise ValueError('finite FP32 batch1 unpadded full prefix+one decision required')
        positions = torch.arange(prefix.shape[1], device=prefix.device)
        self.pos, self.positions = positions[None], positions
        self.valid = mask[:,:,None].to(prefix.dtype)
        self.causal = create_causal_mask(config=self.core.config, input_embeds=prefix,
            attention_mask=mask, cache_position=positions, past_key_values=None, position_ids=self.pos)
        self.rope = self.core.rotary_emb(prefix, self.pos)

    def blocks(self, h, indices):
        for i in indices:
            h = self.core.layers[i](h, attention_mask=self.causal, position_ids=self.pos,
                past_key_value=None, cache_position=self.positions, position_embeddings=self.rope)*self.valid
        return h

    @staticmethod
    def write(memory, value, w):
        return memory+value.unsqueeze(1)*w.transpose(1,2).unsqueeze(-1)

    @staticmethod
    def read(memory, r):
        return (memory*r.transpose(1,2).unsqueeze(-1)).sum(1)

    def route(self, name, query, static=None, kind=None, regions=None, blocked=None):
        logits = self.core.routers[name](query).float()
        if not bool(torch.isfinite(logits).all()):
            raise ValueError('nonfinite router logits')
        if blocked is not None:
            # Recompute a stable softmax, including the almost-one-hot case.
            logits = logits.clone(); logits[:,:,blocked] = -torch.inf
        weights = torch.softmax(logits, -1)
        replace = static is not None and (kind == 'static_both' or
            kind == 'static_write' and name.startswith('write') or
            kind == 'static_read' and name.startswith('read'))
        if replace:
            ri = config.ROUTERS.index(name)
            indices = torch.tensor([config.REGIONS.index(r) for r in regions], device=query.device)
            table = torch.as_tensor(static, device=query.device, dtype=torch.float32)
            weights = table[ri, indices][None]
        if not bool(torch.isfinite(weights).all()) or not bool(torch.allclose(weights.sum(-1), torch.ones_like(weights[:,:,0]), atol=2e-6, rtol=2e-6)):
            raise ValueError('invalid router probability distribution')
        return weights

    def coda(self, hidden):
        hidden = self.blocks(hidden, range(28,32))
        hidden = self.core.norm(hidden)*self.valid
        return self.lm.lm_head(hidden[:,-1])[0]

    def native_logits(self, prefix, mask):
        result = self.lm(inputs_embeds=prefix, attention_mask=mask, use_cache=False, logits_to_keep=1)
        if result.past_key_values is not None:
            raise ValueError('native reference used KV cache')
        return result.logits[0,-1]

    def natural(self, prefix):
        h = prefix*self.valid
        if self.model == 'baseline':
            return self.coda(self.blocks(h, range(28))), None
        memory = torch.stack([h, *[torch.zeros_like(h) for _ in range(4)]], 1)
        values, writes, snapshots, reads, queries = [h], [], [], [], []
        h = self.blocks(h, range(13))
        for t in range(3):
            query = h
            if t:
                h = self.blocks(h, range(13,28))
            value = h
            w = self.route(config.ROUTERS[2*t], query)
            memory = self.write(memory, value, w)
            r = self.route(config.ROUTERS[2*t+1], query)
            h = self.read(memory, r)*self.valid
            values.append(value); writes.append(w); reads.append(r); queries.append(query)
            snapshots.append(dict(memory=memory, query=query, read=h, value=value))
        return self.coda(h), dict(values=values, writes=writes, reads=reads, queries=queries, snapshots=snapshots)

    def early(self, trace):
        # These are the ONLY branch inputs: first-write memory and normal H1.
        m1, h1 = trace['snapshots'][1]['memory'], trace['snapshots'][1]['read']
        r = self.route('read_final', h1)
        return self.coda(self.read(m1, r)*self.valid)

    def strength(self, trace, value):
        m1, m2 = (trace['snapshots'][i]['memory'] for i in (1,2))
        h1 = trace['snapshots'][1]['read']
        memory = m1+value*(m2-m1)
        return self.coda(self.read(memory, self.route('read_final', h1))*self.valid)

    def read_block(self, trace, stage, slot):
        snapshot = trace['snapshots'][stage]
        memory, entry = snapshot['memory'], snapshot['query']
        h = self.read(memory, self.route(config.ROUTERS[2*stage+1], entry, blocked=slot))*self.valid
        for t in range(stage+1,3):
            entry = h
            value = self.blocks(entry, range(13,28))
            memory = self.write(memory, value, self.route(config.ROUTERS[2*t], entry))
            h = self.read(memory, self.route(config.ROUTERS[2*t+1], entry))*self.valid
        return self.coda(h)

    def static(self, prefix, regions, table, kind):
        h = prefix*self.valid
        memory = torch.stack([h, *[torch.zeros_like(h) for _ in range(4)]],1)
        h = self.blocks(h, range(13))
        for t in range(3):
            entry = h
            if t:
                h = self.blocks(h, range(13,28))
            w = self.route(config.ROUTERS[2*t], entry, table, kind, regions)
            memory = self.write(memory, h, w)
            r = self.route(config.ROUTERS[2*t+1], entry, table, kind, regions)
            h = self.read(memory, r)*self.valid
        return self.coda(h)

    def collect(self, prefix, mask, row, description, verify=False):
        self.prepare(prefix,mask)
        result = {}; arrays = {}; validation = {}
        def record(name, logits, layers, routers):
            trajectory = self.checked(layers,routers,1)
            trajectory['effective_model_blocks'] = 32 if self.model == 'baseline' or name == 'early' else 47
            trajectory['branch_only_count'] = name not in ('full','baseline')
            result[name] = dict(metrics.decision(logits,row,description['candidate_ids']),trajectory=trajectory)
        with self.observed(), torch.inference_mode(), torch.autocast(device_type=prefix.device.type, enabled=False):
            self.start(); full, trace = self.natural(prefix)
            native_layers = list(range(13))+list(range(13,28))*2+list(range(28,32))
            record('full' if self.model == 'mesh' else 'baseline', full,
                   native_layers if trace else range(32), config.ROUTERS if trace else [])
            if verify:
                expected = self.native_logits(prefix,mask)
                diagnostic = comparison_diagnostic(full,expected)
                validation = dict(status='RECORDED', full_vocab_max_abs=diagnostic['max_abs'],
                    full_vocab_argmax_equal=int(full.argmax()) == int(expected.argmax()),
                    native_reference_diagnostic=diagnostic, numerical_gate='none; inspect recorded diagnostics')
            if trace:
                arrays, geometry = geometry_arrays(trace)
                validation['decomposition'] = geometry
                self.start(); early = self.early(trace)
                record('early',early,range(28,32),['read_final'])
                # The strength endpoints use the actual same path as early/full.
                for value,name in ((.25,'lambda_025'),(.5,'lambda_050'),(.75,'lambda_075')):
                    self.start(); z = self.strength(trace,value)
                    record(name,z,range(28,32),['read_final'])
                for stage in range(3):
                    for slot in range(5):
                        self.start(); z = self.read_block(trace,stage,slot)
                        route_names = [config.ROUTERS[2*stage+1], *config.ROUTERS[2*(stage+1):]]
                        record(f'read_block_t{stage}_s{slot}',z,
                               list(range(13,28))*(2-stage)+list(range(28,32)),route_names)
                if verify:
                    self.start(); zero = self.strength(trace,0.)
                    self.start(); one = self.strength(trace,1.)
                    zero_diagnostic,one_diagnostic = comparison_diagnostic(zero,early),comparison_diagnostic(one,full)
                    validation['strength_endpoints'] = dict(zero_max_abs=zero_diagnostic['max_abs'],
                        one_max_abs=one_diagnostic['max_abs'],zero_diagnostic=zero_diagnostic,one_diagnostic=one_diagnostic,
                        zero_argmax_equal=int(zero.argmax()) == int(early.argmax()),
                        one_argmax_equal=int(one.argmax()) == int(full.argmax()))
        if set(result) != set(config.conditions(self.model,False)):
            raise ValueError('natural decision inventory differs')
        self.unchanged_objects()
        return result, arrays, validation

    def collect_static(self, prefix,mask,row,description,table):
        if self.model != 'mesh':
            raise ValueError('baseline has no routers')
        self.prepare(prefix,mask); result = {}
        with self.observed(), torch.inference_mode(), torch.autocast(device_type=prefix.device.type, enabled=False):
            for kind in config.STATIC:
                self.start(); z = self.static(prefix,description['regions'],table,kind)
                trace = self.checked(list(range(13))+list(range(13,28))*2+list(range(28,32)),config.ROUTERS,1)
                trace.update(effective_model_blocks=47,branch_only_count=False)
                result[kind] = dict(metrics.decision(z,row,description['candidate_ids']),trajectory=trace)
        self.unchanged_objects()
        return result

    def unchanged_objects(self):
        if self.objects != {n:id(p) for n,p in self.instance.model.named_parameters()}:
            raise ValueError('model Parameter objects changed')
        if self.lm.get_input_embeddings().weight is not self.lm.lm_head.weight:
            raise ValueError('embedding/head alias changed')


def geometry_arrays(trace):
    """Exact pre-coda source decomposition, with vector magnitudes/cancellation."""
    arrays = {}; coefficients, norms, projections, source_cosines = [], [], [], []
    memory_norms, memory_cosines, memories_r, queries_r = [], [], [], []
    error,diagnostics,algebra64 = [],[],[]
    router_arrays = []
    for t in range(3):
        w,r = trace['writes'][t],trace['reads'][t]
        router_arrays += [w[0],r[0]]
        alpha = torch.zeros((*r.shape[:2],4),device=r.device,dtype=r.dtype)
        alpha[:,:,0] = r[:,:,0]
        for j in range(t+1):
            alpha[:,:,j+1] = (trace['writes'][j]*r).sum(-1)
        source = torch.stack(trace['values']+[torch.zeros_like(trace['values'][0])]*(4-len(trace['values'])),2)
        contributions = source*alpha[:,:,:,None]
        expected = contributions.sum(2)
        actual = trace['snapshots'][t]['read']
        diagnostic = comparison_diagnostic(actual,expected)
        error.append(diagnostic['max_abs']);diagnostics.append(diagnostic)
        # Independently reconstruct the real-number algebra in FP64 from the
        # captured FP32 sources/routers; this never enters model forward.
        r64 = r.double()
        memory64 = torch.stack([trace['values'][0].double(),
            *[torch.zeros_like(trace['values'][0],dtype=torch.float64) for _ in range(4)]],1)
        for j in range(t+1):
            memory64 = Engine.write(memory64,trace['values'][j+1].double(),trace['writes'][j].double())
        alpha64 = torch.zeros_like(alpha,dtype=torch.float64)
        alpha64[:,:,0] = r64[:,:,0]
        for j in range(t+1):
            alpha64[:,:,j+1] = (trace['writes'][j].double()*r64).sum(-1)
        algebra64.append(comparison_diagnostic(Engine.read(memory64,r64),
            (source.double()*alpha64[:,:,:,None]).sum(2)))
        n = contributions.norm(dim=-1)
        unit = contributions/n.clamp_min(1e-30)[:,:,:,None]
        cosine = torch.einsum('blsh,blth->blst',unit,unit)
        denominator = actual.square().sum(-1).clamp_min(1e-30)
        projection = (contributions*actual[:,:,None]).sum(-1)/denominator[:,:,None]
        memory = trace['snapshots'][t]['memory'][0].transpose(0,1)
        mn = memory.norm(dim=-1); mu = memory/mn.clamp_min(1e-30)[:,:,None]
        mc = torch.einsum('lsh,lth->lst',mu,mu)
        coefficients.append(alpha[0]); norms.append(n[0]); projections.append(projection[0]); source_cosines.append(cosine[0])
        memory_norms.append(mn); memory_cosines.append(mc)
        memories_r.append(memory[-1]); queries_r.append(trace['queries'][t][0,-1])
    delta = trace['snapshots'][2]['read']-Engine.read(trace['snapshots'][1]['memory'],trace['reads'][2])
    predicted = (trace['writes'][2]*trace['reads'][2]).sum(-1)[:,:,None]*trace['values'][3]
    loop_diagnostic = comparison_diagnostic(delta,predicted)
    memory1_64 = torch.stack([trace['values'][0].double(),
        *[torch.zeros_like(trace['values'][0],dtype=torch.float64) for _ in range(4)]],1)
    for j in range(2):
        memory1_64 = Engine.write(memory1_64,trace['values'][j+1].double(),trace['writes'][j].double())
    memory2_64 = Engine.write(memory1_64,trace['values'][3].double(),trace['writes'][2].double())
    r64 = trace['reads'][2].double()
    loop_algebra64 = comparison_diagnostic(Engine.read(memory2_64,r64)-Engine.read(memory1_64,r64),
        (trace['writes'][2].double()*r64).sum(-1)[:,:,None]*trace['values'][3].double())
    for name,value in dict(router_probabilities=torch.stack(router_arrays), source_coefficients=torch.stack(coefficients),
        source_contribution_norms=torch.stack(norms), source_signed_projections=torch.stack(projections),
        source_cosines=torch.stack(source_cosines), memory_norms=torch.stack(memory_norms),
        memory_cosines=torch.stack(memory_cosines), readout_memories=torch.stack(memories_r),
        readout_queries=torch.stack(queries_r), readout_sources=torch.stack([v[0,-1] for v in trace['values']]),
        loop1_read_write_overlap=(trace['writes'][2]*trace['reads'][2]).sum(-1)[0],
        loop1_effective_update_norm=predicted.norm(dim=-1)[0]).items():
        arrays[name] = value.detach().cpu().float().numpy()
    return arrays, dict(source_reconstruction_max_abs=error,
        loop1_effective_update_identity_max_abs=loop_diagnostic['max_abs'],
        source_reconstruction_diagnostics=diagnostics,fp64_source_algebra_diagnostics=algebra64,
        loop1_effective_update_diagnostic=loop_diagnostic,fp64_loop1_algebra_diagnostic=loop_algebra64,
        numerical_gate='none; finite-value and structural checks remain',
        coefficients_are_not_percentages=True, attribution_location='before_nonlinear_coda')
