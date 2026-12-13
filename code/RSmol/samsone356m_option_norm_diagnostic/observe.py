"""Observe the SAME native forward; detached earlier gates receive a real coda."""
from contextlib import contextmanager
import random
import numpy as np
import torch
from .metrics import statistics


class NativeObservation:
    def __init__(self, model, batch, recurrent):
        self.model, self.batch, self.recurrent = model, batch, recurrent
        self.lm = model.audio_lm.text_model.model
        self.inputs, self.anchors, self.handles = {}, [], []

    def __enter__(self):
        def inputs(_m, _args, kwargs):
            self.inputs = {k: kwargs[k].detach() for k in ('inputs_embeds', 'attention_mask', 'labels')}
        self.handles.append(self.lm.register_forward_pre_hook(inputs, with_kwargs=True))
        if self.recurrent:
            self.handles.append(self.lm.model.shared_gate.register_forward_hook(
                lambda _m, _args, out: self.anchors.append(out.detach())))
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.anchors.clear()
        self.inputs.clear()

    @torch.no_grad()
    def finish(self, output):
        labels, attention = self.inputs['labels'], self.inputs['attention_mask']
        target = labels.ne(-100) & attention.bool()
        first = target.long().argmax(-1)
        if not bool(target.any(-1).all()) or not bool((first >= 52).all()):
            raise ValueError('native first-answer label boundary required')
        rows = torch.arange(labels.shape[0], device=labels.device)
        ids, gold = self.batch['option_token_ids'], self.batch['gold_option_mask']
        first_gold = labels[rows, first]
        if not bool(((ids == first_gold[:, None]) & gold).any(-1).all()):
            raise ValueError('native first answer token is outside gold option set')
        raw = [output.logits[rows, first-1].detach()]
        if self.recurrent:
            if len(self.anchors) != 3:
                raise ValueError('three actual post-gate anchors required')
            from transformers.models.llama.modeling_llama import create_causal_mask
            decoder = self.lm.model
            x = self.inputs['inputs_embeds']
            positions = torch.arange(x.shape[1], device=x.device)
            position_ids = positions[None, :]
            devices = [x.device.index] if x.device.type == 'cuda' else []
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                with torch.random.fork_rng(devices=devices):
                    mask = create_causal_mask(config=decoder.config, input_embeds=x,
                        attention_mask=attention, cache_position=positions,
                        past_key_values=None, position_ids=position_ids)
                    rope = decoder.rotary_emb(x, position_ids)
                    early = []
                    for h in self.anchors[:2]:
                        for layer in decoder.layers[25:32]:
                            h = layer(h, attention_mask=mask, position_ids=position_ids,
                                past_key_value=None, cache_position=positions, position_embeddings=rope)
                        early.append(self.lm.lm_head(decoder.norm(h)[rows, first-1]))
                    raw = early + raw
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
        self.model._diagnostic_sums = statistics(raw, ids, gold)


@contextmanager
def observation(model, batch, recurrent):
    if getattr(model, 'diagnostic_enabled', False):
        with NativeObservation(model, batch, recurrent) as observer:
            yield observer
    else:
        yield None
