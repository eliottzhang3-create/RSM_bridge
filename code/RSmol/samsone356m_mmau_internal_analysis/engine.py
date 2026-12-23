"""MMAU whole-audio/cyclic-view exits plus original-view R2 mechanisms."""
import importlib
import torch
from samsone356m_internal_common.engine import Engine as Parent, CORE, CODA, record
from samsone356m_mesh_mmar_analysis.engine import comparison_diagnostic
from samsone356m_internal_common.configuration import ROUTERS
from . import config


class Engine(Parent):
    def __init__(self, instance, variant):
        super().__init__(instance, mesh=variant == 'mesh')
        self.variant = variant
        if variant == 'mesh' and type(self.core) is not importlib.import_module(config.MODELS[variant]['package']+'.recurrent').MeshDecoder:
            raise ValueError('wrong MeSH495 decoder')

    def collect(self, prefix, mask, row, d, order, shift=0, audio='correct', verify=False):
        self.prepare(prefix, mask)
        out, audit, arrays = {}, dict(validation={}, mechanisms={}), {}
        expected = config.names(self.variant, audio, shift)
        with self.observed(), torch.inference_mode(), torch.autocast(device_type=prefix.device.type, enabled=False):
            if self.variant == 't1':
                self.start()
                z = self.coda(self.blocks(prefix*self.valid, range(28)))
                audit['normal_trace'] = self.checked(range(32), [], 1)
                out['Baseline'] = record(z, row, d, order, 'baseline', range(32), 32)
                normal = z
            else:
                self.start()
                state = self.first(prefix)
                audit['first_trace'] = self.checked([*range(13), *CORE], ROUTERS, 0)
                self.start()
                full, u2 = self.second(state)
                audit['second_trace'] = self.checked(CORE, [], 0)
                audit['geometry'] = self.geometry(state, full, u2, d)
                if shift == 0 and audio == 'correct':
                    arrays['router_probabilities'] = torch.stack(list(state['routers'].values()))[:, 0].cpu().numpy()
                logits = {}

                def emit(name, hidden, layers=CODA):
                    self.start()
                    z = self.coda(hidden)
                    self.checked(CODA, [], 1)
                    meta = expected[name]
                    out[name] = record(z, row, d, order, meta['kind'], layers, meta['logical'])
                    logits[name] = z

                emit('Early', state['early'])
                emit('Full', full)
                normal = logits['Full']
                primary = audio == 'correct' and shift == 0
                if primary:
                    delta = full-state['early']
                    for strength, name in config.STRENGTH:
                        emit(name, state['early']+strength*delta)
                    for region in config.DROP:
                        selected = self.masks(d)[region]
                        emit('drop_'+region, torch.where(selected[None, :, None], state['early'], full))
                    for name, (query, key) in config.EDGES.items():
                        block_mask, detail = self.knockout(d, query, key)
                        self.start()
                        damaged, _ = self.second(state, mask=block_mask)
                        detail['actual_trace'] = self.checked(CORE, [], 0)
                        detail['first_core_reused'] = True
                        detail['router_weights_shared'] = True
                        audit['mechanisms'][name] = detail
                        emit(name, damaged, [*CORE, *CODA])
                if verify:
                    self.start()
                    zero = self.coda(state['early']+0*(full-state['early']))
                    self.checked(CODA, [], 1)
                    self.start()
                    one = self.coda(state['early']+(full-state['early']))
                    self.checked(CODA, [], 1)
                    audit['validation']['strength_endpoints'] = dict(zero=comparison_diagnostic(zero, logits['Early']),
                        one=comparison_diagnostic(one, logits['Full']),
                        zero_candidate_equal=int(zero[d['candidate_ids']].argmax()) == int(logits['Early'][d['candidate_ids']].argmax()),
                        one_candidate_equal=int(one[d['candidate_ids']].argmax()) == int(logits['Full'][d['candidate_ids']].argmax()))
                    old = self.causal
                    n = prefix.shape[1]
                    noop = torch.zeros(1, 1, n, n, device=prefix.device)
                    noop.masked_fill_(torch.ones(n, n, device=prefix.device, dtype=torch.bool).triu(1)[None, None], -torch.inf)
                    self.start()
                    unchanged, _ = self.second(state, mask=noop)
                    zz = self.coda(unchanged)
                    self.checked([*CORE, *CODA], [], 1)
                    audit['validation']['explicit_causal_noop'] = dict(comparison_diagnostic(zz, normal),
                        candidate_argmax_equal=int(zz[d['candidate_ids']].argmax()) == int(normal[d['candidate_ids']].argmax()))
            if verify:
                self.start()
                audit['validation']['native_full'] = self.reference_check(normal, prefix, mask, d['candidate_ids'])
                self.checked(range(32) if self.variant == 't1' else [*range(13), *CORE, *CORE, *CODA],
                             [] if self.variant == 't1' else ROUTERS, 1)
        self.unchanged_objects()
        if set(out) != set(expected):
            raise ValueError('MMAU decision inventory differs')
        return out, audit, arrays
