"""Explicit frozen branches using the unchanged recurrent decoder primitives.

No forward replacement, model mutation, cached memory or candidate tokens.
All coda calls process the complete prefix before the last-position readout.
"""
import importlib

from . import config


def readouts(lm, prefix, family):
    import torch
    import torch.nn.functional as F

    if family not in config.TARGETS:
        raise ValueError('unknown family')
    if prefix.ndim != 3 or prefix.shape[0] != 1 or prefix.dtype != torch.float32:
        raise ValueError('expected batch1 FP32 complete prefix')
    if any(m.training for m in lm.modules()) or any(p.dtype != torch.float32 for p in lm.parameters()):
        raise ValueError('all LM modules must be eval and FP32')
    if family == 'base':
        trace = []
        handles = [layer.register_forward_pre_hook(lambda _m, _args, i=i: trace.append(i))
                   for i, layer in enumerate(lm.model.layers)]
        try:
            output = lm(inputs_embeds=prefix, attention_mask=None, labels=None, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        if trace != list(range(30)):
            raise ValueError(f'baseline native layer schedule differs: {trace}')
        if output.past_key_values is not None:
            raise ValueError('unexpected cache')
        return {'base_full': output.logits[0, -1].clone()}, {
            'base_full': {'physical_schedule': trace, 'source': 'native_forward'}}

    backend = importlib.import_module('recursive_model_5_10x2_5_mesh' if family == 'mesh'
                                      else 'recursive_model_5_10_5')
    if not isinstance(lm, backend.RecursiveLlamaForCausalLM):
        raise TypeError('loaded LM is not the approved recurrent implementation')
    core = lm.model
    if len(core.layers) != 20 or len({id(layer) for layer in core.layers}) != 20:
        raise ValueError('expected twenty distinct physical layers')
    length = prefix.shape[1]
    positions = torch.arange(length, device=prefix.device)
    position_ids = positions.unsqueeze(0)
    mask = backend._causal_mask(attention_mask=None, batch_size=1, query_length=length,
        past_length=0, dtype=prefix.dtype, device=prefix.device)
    rope = core.rotary_emb(prefix, position_ids=position_ids)
    call = backend._call_layer if family == 'mesh' else backend._call_decoder_layer

    def stack(hidden, indices):
        actual = []
        for index in indices:
            hidden = call(core.layers[index], hidden, attention_mask=mask, position_ids=position_ids,
                cache=None, use_cache=False, cache_position=positions,
                position_embeddings=rope, output_attentions=False)[0]
            actual.append(index)
        return hidden, actual

    result, evidence = {}, {}

    def coda(name, hidden, previous, **details):
        hidden, trace = stack(hidden, range(15, 20))
        # Same full-sequence final norm/head arithmetic as the original model.
        result[name] = lm.lm_head(core.norm(hidden))[0, -1].clone()
        evidence[name] = {'physical_schedule': previous + trace, 'coda_positions': length,
                          'final_norm_calls': 1, 'use_cache': False, **details}

    p, trace_p = stack(prefix, range(5))
    if family == 'recursive':
        c1, trace1 = stack(p, range(5, 15))
        coda('recursive_t1', c1, trace_p + trace1)
        c2, trace2 = stack(c1, range(5, 15))
        coda('recursive_t2', c2, trace_p + trace1 + trace2)
    else:
        if len(core.write_routers) != 3 or len(core.read_routers) != 3 or core.memory_slots != 5:
            raise ValueError('expected five-slot MeSH with three read/write pairs')

        def route(router, query):
            return F.softmax(router(query).float(), dim=-1).to(query.dtype)

        def read(memory, index, query):
            return core._read(memory, route(core.read_routers[index], query))

        def write(memory, index, query, value):
            return core._write(memory, value, route(core.write_routers[index], query))

        memory = torch.zeros((1, 5, length, prefix.shape[-1]), device=prefix.device, dtype=prefix.dtype)
        memory[:, 0] = prefix
        memory = write(memory, 0, p, p)
        h0 = read(memory, 0, p)
        c1, trace1 = stack(h0, range(5, 15))
        m1 = write(memory, 1, h0, c1)
        # Compute both early exits before any second-loop execution or write.
        coda('mesh_t1_direct', read(m1, 2, h0), trace_p + trace1,
              memory_writes=[0, 1], read_router=2, query='H0_loop1_input')
        h1 = read(m1, 1, h0)
        coda('mesh_t1_bridge', read(m1, 2, h1), trace_p + trace1,
              memory_writes=[0, 1], read_router=2, query='H1_normal_read1')
        c2, trace2 = stack(h1, range(5, 15))
        m2 = write(m1, 2, h1, c2)
        coda('mesh_t2', read(m2, 2, h1), trace_p + trace1 + trace2,
              memory_writes=[0, 1, 2], read_router=2, query='H1_normal_read1')
    return result, evidence


def check_native(lm, prefix, actual, family):
    import torch
    expected = lm(inputs_embeds=prefix, attention_mask=None, labels=None, use_cache=False)
    if expected.past_key_values is not None:
        raise ValueError('native equivalence forward returned cache')
    reference = expected.logits[0, -1]
    tol = config.PROTOCOL['native_equivalence']
    if not torch.allclose(actual, reference, atol=tol['atol'], rtol=tol['rtol']):
        raise ValueError(f'full-branch/native logits differ; max_abs={float((actual-reference).abs().max())}')
    return {'status': 'PASS', 'compared_vocabulary_logits': int(reference.numel()),
            'max_abs_error': float((actual-reference).abs().max()),
            'atol': tol['atol'], 'rtol': tol['rtol'], 'family': family}
