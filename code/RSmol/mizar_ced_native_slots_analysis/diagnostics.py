"""Native memory reconstruction, source geometry and frozen decision lenses."""
import numpy as np
from mizar_ced_loop_exit_analysis import scoring
from . import config


def rms(value):
    return np.sqrt(np.mean(np.square(value, dtype=np.float64), axis=-1))


def cosine(left, right):
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    denominator = np.linalg.norm(left, axis=-1)*np.linalg.norm(right, axis=-1)
    result = np.full(denominator.shape, np.nan, dtype=np.float64)
    return np.divide(np.sum(left*right, axis=-1), denominator, out=result, where=denominator > 0)


def projection_fraction(components, total):
    denominator = np.sum(total.astype(np.float64)**2, axis=-1)
    numerator = np.einsum('tkd,td->tk', components.astype(np.float64), total.astype(np.float64))
    return np.divide(numerator, denominator[:, None], out=np.full_like(numerator, np.nan),
                     where=denominator[:, None] > 0)


def reduce_regions(array, masks):
    """Question-level token means and finite counts; token axis is the first."""
    result = {}
    value = np.asarray(array, dtype=np.float64)
    for name, mask in zip(config.REGIONS, masks):
        selected = value[mask]
        finite = np.isfinite(selected)
        count = finite.sum(axis=0)
        numerator = np.where(finite, selected, 0).sum(axis=0)
        mean = np.divide(numerator, count, out=np.full(np.shape(numerator), np.nan), where=count > 0)
        result[name] = {'mean': nullable(mean), 'finite_tokens': np.asarray(count).tolist()}
    return result


def nullable(value):
    if isinstance(value, np.ndarray):
        return nullable(value.tolist())
    if isinstance(value, list):
        return [nullable(x) for x in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def js_divergence(left, right):
    # Cast before clipping: float32 can otherwise round the float64 floor to
    # zero when a learned router has exact-zero softmax probabilities.
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    average = (left+right)/2
    tiny = np.finfo(np.float64).tiny
    return .5*np.sum(left*np.log(np.maximum(left, tiny)/np.maximum(average, tiny))+
                    right*np.log(np.maximum(right, tiny)/np.maximum(average, tiny)), axis=-1)


def native_memory(observer):
    import torch
    core = observer.lm.model
    source = [observer.tensors[name] for name in config.SOURCES]
    memory = torch.zeros((1, 5, source[0].shape[1], source[0].shape[2]),
                         device=source[0].device, dtype=source[0].dtype)
    memory[:, 0] = source[0]
    memories, reads = [memory], []
    errors = []
    for phase, destination in enumerate(('H0', 'H1', 'final_read')):
        memory = core._write(memory, source[phase+1], observer.routes[phase, 'write'])
        read = core._read(memory, observer.routes[phase, 'read'])
        error = float((read-observer.tensors[destination]).abs().max())
        if not torch.equal(read, observer.tensors[destination]):
            raise ValueError(f'native memory read reconstruction differs at {destination}: {error}')
        memories.append(memory)
        reads.append(read)
        errors.append(error)
    return memories, reads, errors


def lens(lm, record, vectors):
    """Six decision vectors per phase: slot0..4 and actual native read."""
    import torch
    values = torch.stack(vectors, dim=0)
    logits = lm.lm_head(lm.model.norm(values)).float()
    result = []
    for vector, output in zip(vectors, logits):
        ids = output.topk(min(10, output.numel())).indices.tolist()
        gold = record['gold_index']
        rank = None
        if gold is not None:
            target = record['candidate_token_ids'][gold]
            rank = int((output > output[target]).sum())+1
        result.append({**scoring.from_logits(record, output), 'top10_vocab_ids': ids,
            'gold_vocab_rank_competition': rank, 'input_rms': float(vector.square().mean().sqrt()),
            'zero_vector': bool(vector.abs().max() == 0)})
    return result


def observe(observer, record, region_masks, full_trace=False):
    import torch
    observer.validate()
    source_tensors = [observer.tensors[name] for name in config.SOURCES]
    sources = np.stack([x.detach().cpu().numpy()[0] for x in source_tensors])
    arrays = {'decision_sources': sources[:, -1].copy(),
        'layer_rms': np.stack([x.numpy() for x in observer.layer_rms]),
        'loop_output_cosine': np.stack([observer.paired_cosine[i].numpy() for i in range(5, 15)]),
        'loop_output_relative_change': np.stack([observer.paired_relative_change[i].numpy() for i in range(5, 15)]),
        'source_gram': np.einsum('atd,btd->tab', sources.astype(np.float64), sources.astype(np.float64)),
        'source_rms': rms(sources).T}
    summary = {'layers': {'rms': reduce_regions(arrays['layer_rms'].T, region_masks),
        'loop1_loop2_output_cosine': reduce_regions(arrays['loop_output_cosine'].T, region_masks),
        'loop1_loop2_relative_change': reduce_regions(arrays['loop_output_relative_change'].T, region_masks)},
        'sources': {'rms': reduce_regions(arrays['source_rms'], region_masks)}}
    if full_trace:
        arrays['full_sources'] = sources
    if observer.family != 'mesh':
        return arrays, summary, {}

    memories_t, reads_t, errors = native_memory(observer)
    routes = np.stack([np.stack([observer.routes[phase, direction].detach().cpu().numpy()[0]
                      for direction in ('write', 'read')]) for phase in range(3)])
    arrays['route_probabilities'] = routes
    arrays['route_loop2_minus_loop1'] = routes[2]-routes[1]
    arrays['route_loop1_loop2_jsd'] = js_divergence(routes[1], routes[2])
    arrays['decision_memories'] = np.stack([m.detach().cpu().numpy()[0, :, -1] for m in memories_t])
    arrays['decision_reads'] = np.stack([x.detach().cpu().numpy()[0, -1] for x in reads_t])
    summary['native_reconstruction'] = {'status': 'PASS', 'max_abs_error_by_phase': errors,
                                       'slot_source_sum_max_abs_error': []}
    summary['routing'], summary['memory'], summary['read'] = {}, {}, {}
    summary['loop_routing'] = {direction: {
        'loop2_minus_loop1': reduce_regions(arrays['route_loop2_minus_loop1'][i], region_masks),
        'jsd': reduce_regions(arrays['route_loop1_loop2_jsd'][i], region_masks)}
        for i, direction in enumerate(('write', 'read'))}
    arrays_by_metric = {name: [] for name in ('memory_rms', 'memory_slot_cosine', 'memory_update_rms',
        'read_component_rms', 'read_component_cosine_total', 'read_component_projection_fraction',
        'read_source_coefficients', 'read_source_rms', 'read_source_cosine_total',
        'read_source_projection_fraction', 'read_rms', 'read_cancellation_ratio')}
    coefficients = np.zeros((sources.shape[1], 5, 4), dtype=np.float64)
    coefficients[:, 0, 0] = 1.
    for stage, memory_t in enumerate(memories_t):
        memory = memory_t.detach().cpu().numpy()[0].transpose(1, 0, 2)
        if stage:
            coefficients[:, :, stage] = routes[stage-1, 0]
        reconstruction = np.einsum('tsa,atd->tsd', coefficients, sources.astype(np.float64))
        error = np.max(np.abs(reconstruction-memory))
        if not np.allclose(reconstruction, memory, atol=2e-5, rtol=2e-5):
            raise ValueError('source-to-slot reconstruction differs from native additive writes')
        summary['native_reconstruction']['slot_source_sum_max_abs_error'].append(float(error))
        memory_rms = rms(memory)
        pairwise = cosine(memory[:, :, None, :], memory[:, None, :, :])
        arrays_by_metric['memory_rms'].append(memory_rms)
        arrays_by_metric['memory_slot_cosine'].append(pairwise)
        summary['memory'][config.MEMORY_PHASES[stage]] = {
            'rms': reduce_regions(memory_rms, region_masks),
            'slot_cosine': reduce_regions(pairwise, region_masks)}
        if not stage:
            continue
        phase = stage-1
        read = reads_t[phase].detach().cpu().numpy()[0]
        read_weights = routes[phase, 1]
        components = read_weights[:, :, None]*memory
        source_coeff = np.einsum('ts,tsa->ta', read_weights.astype(np.float64), coefficients)
        source_components = source_coeff[:, :, None]*sources.transpose(1, 0, 2)
        write = routes[phase, 0, :, :, None]*sources[stage, :, None, :]
        arrays_by_metric['memory_update_rms'].append(rms(write))
        summary['memory'][config.MEMORY_PHASES[stage]]['update_rms'] = reduce_regions(rms(write), region_masks)
        values = {
            'read_component_rms': rms(components),
            'read_component_cosine_total': cosine(components, read[:, None]),
            'read_component_projection_fraction': projection_fraction(components, read),
            'read_source_coefficients': source_coeff,
            'read_source_rms': rms(source_components),
            'read_source_cosine_total': cosine(source_components, read[:, None]),
            'read_source_projection_fraction': projection_fraction(source_components, read),
            'read_rms': rms(read),
            'read_cancellation_ratio': np.divide(rms(components).sum(axis=1), rms(read),
                out=np.full(len(read), np.nan), where=rms(read) > 0)}
        for name, value in values.items():
            arrays_by_metric[name].append(value)
        summary['read'][config.PHASES[phase]] = {name: reduce_regions(value, region_masks)
                                               for name, value in values.items()}
        for direction_index, direction in enumerate(('write', 'read')):
            probability = routes[phase, direction_index].astype(np.float64)
            entropy = -np.sum(probability*np.log(np.maximum(probability, np.finfo(float).tiny)), axis=-1)
            assignment = np.eye(5)[probability.argmax(axis=-1)]
            summary['routing'][config.PHASES[phase]+'/'+direction] = {
                'probabilities': reduce_regions(probability, region_masks),
                'entropy': reduce_regions(entropy, region_masks),
                'max_probability': reduce_regions(probability.max(axis=-1), region_masks),
                'argmax_assignment': reduce_regions(assignment, region_masks)}
    for name, values in arrays_by_metric.items():
        arrays[name] = np.stack(values)
    lenses = {}
    for phase in range(3):
        vectors = [memories_t[phase+1][0, b, -1] for b in range(5)]+[reads_t[phase][0, -1]]
        names = [f'slot{b}' for b in range(5)]+['native_read']
        lenses[config.PHASES[phase]] = dict(zip(names, lens(observer.lm, record, vectors)))
    return arrays, summary, lenses


def condition_differences(clean_arrays, silence_arrays, masks):
    """Within-question differences, retaining actual per-token route changes."""
    result = {'layer_rms_clean_minus_silence': reduce_regions(
        (clean_arrays['layer_rms']-silence_arrays['layer_rms']).T, masks)}
    if 'route_probabilities' in clean_arrays:
        left = clean_arrays['route_probabilities'].astype(np.float64)
        right = silence_arrays['route_probabilities'].astype(np.float64)
        jsd = js_divergence(left, right)
        result['routing'] = {}
        for phase in range(3):
            for direction, name in enumerate(('write', 'read')):
                result['routing'][config.PHASES[phase]+'/'+name] = {
                    'probability_delta': reduce_regions(left[phase, direction]-right[phase, direction], masks),
                    'jsd': reduce_regions(jsd[phase, direction], masks)}
    return result
