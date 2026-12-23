"""One correct first Core, then independent CA-only Core2+Coda branches."""
import copy
import importlib
import torch
from samsone356m_internal_common.engine import Engine as Parent, CORE, CODA, record, vector_change
from samsone356m_mesh_mmar_analysis.engine import comparison_diagnostic
from samsone356m_internal_common.configuration import ROUTERS
from . import config, retrieval


class Engine(Parent):
    def __init__(self, instance, variant):
        super().__init__(instance)
        self.variant = variant
        self.spec = config.MODELS[variant]
        if type(self.core) is not importlib.import_module(self.spec['package']+'.recurrent').MeshDecoder:
            raise ValueError('wrong CA decoder class')

    def collect(self, prefix, mask, row, d, context, donor, query, verify=False):
        self.prepare(prefix, mask)
        device = prefix.device
        context = {k: v.to(device) for k, v in context.items()}
        donor = {k: v.to(device) for k, v in donor.items()}
        offset = prefix.shape[1]-len(query['option_ids'])
        if offset != 52:
            raise ValueError('native single-clip prefix offset must be52')
        option_ids = torch.tensor([[-1]*offset+query['option_ids']], device=device)
        positions = query['body_end_positions'] if self.variant == 'bodylast' else None
        if positions is None:
            query_mask = option_ids >= 0
        else:
            query_mask = torch.zeros_like(option_ids, dtype=torch.bool)
            for i in positions:
                if i >= 0:
                    query_mask[0, offset+i] = True
        labels = torch.tensor([i >= 0 for i in d['option_label_ids']], device=device)
        bodies = torch.tensor([i >= 0 for i in d['option_body_ids']], device=device)
        results, audit, arrays = {}, dict(validation={}, branches={}), {}
        order = list(range(len(row['choices'])))
        keep = row['row_index'] in config.CASE_ROWS
        with self.observed(), torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            self.start()
            state = self.first(prefix)
            audit['first_trace'] = self.checked([*range(13), *CORE], ROUTERS, 0)
            audit['query'] = dict(policy=query['policy'], query_sha256=query['sha256'],
                                  positions=query_mask[0].nonzero().flatten().cpu().tolist(),
                                  option_ids=option_ids[0, query_mask[0]].cpu().tolist(),
                                  label_positions=(query_mask[0] & labels).nonzero().flatten().cpu().tolist(),
                                  body_positions=(query_mask[0] & bodies).nonzero().flatten().cpu().tolist(),
                                  option_format_positions=(query_mask[0] & ~labels & ~bodies).nonzero().flatten().cpu().tolist())
            self.start()
            z = self.coda(state['early'])
            self.checked(CODA, [], 1)
            results['Early'] = record(z, row, d, order, 'early', CODA, 32)
            normal_delta = None
            logits = {}
            aliases = config.protocol()['aliases'].get(self.variant, {})
            for name in config.CONDITIONS:
                if name == 'Early':
                    continue
                if name in aliases:
                    base = aliases[name]
                    results[name] = copy.deepcopy(results[base])
                    results[name]['alias_of'] = base
                    audit['branches'][name] = dict(alias_of=base, core_recomputed=False, reason='exact trained injection support')
                    continue
                active = donor if name == 'CA-Donor' else context
                mode = name if name in ('CA-Coarse', 'CA-Uniform', 'CA-Shared') else 'Normal'
                if name == 'CA-Off':
                    delta, diag, heatmap = torch.zeros_like(prefix), dict(mode=name), {}
                elif name in ('CA-Label-Off', 'CA-Body-Off'):
                    selected = labels if name == 'CA-Label-Off' else bodies
                    delta = normal_delta.masked_fill(selected[None, :, None], 0)
                    diag, heatmap = dict(mode=name, attention_identical_to='Normal'), {}
                else:
                    delta, diag, heatmap = retrieval.retrieve(self.core.acoustic, state['u1'], active['high'], active['ca_mask'],
                        query_mask, option_ids, mode, counts=active['counts'], keep_attention=keep)
                if name == 'Normal':
                    normal_delta = delta
                    if verify:
                        native_delta = self.core.acoustic(state['u1'], context['high'], context['ca_mask'], query_mask)
                        audit['validation']['native_CA_residual'] = comparison_diagnostic(delta, native_delta)
                self.start()
                full, u2 = self.second(state, delta)
                z = self.coda(full)
                trace = self.checked([*CORE, *CODA], [], 1)
                results[name] = record(z, row, d, order, 'ca', [*CORE, *CODA], 47)
                logits[name] = z
                if name == 'CA-Off':
                    off_full, off_u2 = full, u2
                selected = query_mask[0]
                if name == 'Normal':
                    audit['normal_geometry'] = self.geometry(state, full, u2, d)
                    arrays['router_probabilities'] = torch.stack(list(state['routers'].values()))[:, 0].cpu().numpy()
                    arrays['normal_CA_residual_norm'] = delta[0].double().norm(dim=-1).float().cpu().numpy()
                    normal_full, normal_u2 = full, u2
                diag.update(trace=trace, core_recomputed=True, first_core_reused=True,
                    router_weights_shared=True, native50_unchanged=True,
                    injection=vector_change(state['x2'][:, selected], (state['x2']+delta)[:, selected], self.core.layers[13].input_layernorm),
                    increment_identity=comparison_diagnostic(full-state['early'], (state['w1']*state['rf']).sum(-1)[:, :, None]*u2))
                if name != 'Normal':
                    diag['core2_change'] = {r: vector_change(normal_u2[:, s], u2[:, s]) for r, s in self.masks(d).items()}
                    diag['coda_input_change'] = {r: vector_change(normal_full[:, s], full[:, s], self.core.layers[28].input_layernorm) for r, s in self.masks(d).items()}
                audit['branches'][name] = diag
                for key, value in heatmap.items():
                    arrays[name.replace('-', '_')+'_'+key] = value
            if verify:
                self.start()
                audit['validation']['native_full'] = self.reference_check(logits['Normal'], prefix, mask, d['candidate_ids'],
                    acoustic_features=context['high'], acoustic_mask=context['ca_mask'], option_mask=query_mask)
                self.checked([*range(13), *CORE, *CORE, *CODA], ROUTERS, 1)
                audit['validation']['CA_effect_identity'] = comparison_diagnostic(normal_full-off_full,
                    (state['w1']*state['rf']).sum(-1)[:, :, None]*(normal_u2-off_u2))
        self.unchanged_objects()
        if set(results) != set(config.CONDITIONS):
            raise ValueError('CA condition inventory differs')
        return results, audit, arrays
