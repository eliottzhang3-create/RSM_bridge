"""BF16 native prefill and read-only last-query Q/K observation; no attention dispatch changes."""
from contextlib import contextmanager
import torch
from . import config


def attention_row(q, k, cos, sin, scaling, mask=None):
    """FP32 measurement of mathematical attention from actual BF16 post-RoPE Q/K.

    q/k: [1, heads, S, D], no KV cache, final query sees keys 0..S-1.
    The original forward's tensors and backend are never replaced.
    """
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    if q.shape[0] != 1 or q.shape[2:] != k.shape[2:] or q.shape[1] % k.shape[1]:
        raise ValueError('invalid batch/GQA/no-cache QK shapes')
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = k.repeat_interleave(q.shape[1]//k.shape[1], dim=1)
    scores = torch.matmul(q[:, :, -1:].float(), k.float().transpose(-1, -2))*scaling
    if mask is not None:
        if mask.ndim != 4 or mask.shape[-1] != k.shape[2]:
            raise ValueError('unexpected native attention mask layout')
        last = mask[..., -1:, :]
        if last.dtype == torch.bool:
            scores = scores.masked_fill(~last, float('-inf'))
        else:
            scores = scores+last.float()
    row = torch.softmax(scores, dim=-1)[0, :, 0]
    if not torch.isfinite(row).all() or not torch.isfinite(scores).any(-1).all():
        raise ValueError('invalid observed attention row')
    return row


class Observer:
    def __init__(self, decoder):
        self.decoder = decoder
        self.trace, self.rows, self.handles, self.pending = [], [], [], {}

    def before(self, i):
        def hook(module, args, kw):
            if kw.get('past_key_value') is not None:
                raise ValueError('observation forbids KV cache')
            hidden = kw.get('hidden_states', args[0] if args else None)
            if hidden is None or hidden.shape[0] != 1:
                raise ValueError('observation requires batch1')
            self.pending[i] = dict(position=kw['position_embeddings'], mask=kw.get('attention_mask'),
                                   shape=hidden.shape[:2])
        return hook

    def projection(self, i, name):
        def hook(module, args, output):
            self.pending[i][name] = output.detach()
        return hook

    def after(self, i):
        def hook(module, args, output):
            item = self.pending.pop(i)
            shape = (*item['shape'], -1, module.head_dim)
            q = item['q'].view(shape).transpose(1, 2)
            k = item['k'].view(shape).transpose(1, 2)
            row = attention_row(q, k, *item['position'], module.scaling, item['mask'])
            self.rows.append(row[:, 1:51].sum(-1).cpu())
            self.trace.append(i)
        return hook

    def __enter__(self):
        try:
            for i, layer in enumerate(self.decoder.layers):
                attn = layer.self_attn
                self.handles.extend((attn.register_forward_pre_hook(self.before(i), with_kwargs=True),
                                     attn.q_proj.register_forward_hook(self.projection(i, 'q')),
                                     attn.k_proj.register_forward_hook(self.projection(i, 'k')),
                                     attn.register_forward_hook(self.after(i))))
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *unused):
        for handle in self.handles:
            handle.remove()
        self.handles.clear(); self.pending.clear()


def construct(a, device='cpu'):
    from samsone356m_eval.model import construct as native
    before = a.checkpoint.stat()
    instance, audit = native(a, device=device, dtype='bfloat16')
    after = a.checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('checkpoint changed during loading/hash')
    instance.model.text_model.model.set_attn_implementation('sdpa')
    runtime = Runtime(instance)
    audit['experiment_protocol'] = config.protocol()
    return runtime, audit


class PrefixCaptured(Exception):
    pass


class Runtime:
    def __init__(self, instance):
        from transformers.models.llama.modeling_llama import LlamaModel
        self.instance = instance
        self.lm = instance.model.text_model.model
        if (type(self.lm.model) is not LlamaModel or len(self.lm.model.layers) != 32
                or self.lm.config.hidden_size != 960 or self.lm.config.num_attention_heads != 15
                or self.lm.config.num_key_value_heads != 5
                or self.lm.config._attn_implementation != 'sdpa'):
            raise ValueError('expected native32/960/15:5 SDPA Samsone356M')
        self.parameter_ids = {n: id(p) for n, p in instance.model.named_parameters()}
        self.verify_parameters()
        if any(not torch.isfinite(p).all() for p in instance.model.parameters()):
            raise ValueError('nonfinite BF16 model parameter')

    def verify_parameters(self):
        model = self.instance.model
        if ({n: id(p) for n, p in model.named_parameters()} != self.parameter_ids
                or any(p.dtype != torch.bfloat16 or p.requires_grad for p in model.parameters())
                or any(m.training for m in model.modules())
                or model.text_model.embedding_layer.weight is not self.lm.lm_head.weight
                or [l.self_attn.layer_idx for l in self.lm.model.layers] != list(range(32))):
            raise ValueError('BF16/frozen/eval/parameters/tie/layer identity changed')

    def prefix(self, record, silence=False):
        instance = self.instance; lm = self.lm
        captured, wave, calls = {}, {}, []
        had = 'generate' in lm.__dict__; previous = lm.__dict__.get('generate')
        def capture(**kw):
            captured.update(prefix=kw['inputs_embeds'].detach(), mask=kw['attention_mask'].detach())
            raise PrefixCaptured()
        def frontend(module, args):
            x, mask = args
            if x.shape != (1, 480000) or x.dtype != torch.float32 or mask.shape != x.shape:
                raise ValueError('unexpected native preprocessed waveform/mask')
            wave.update(samples=x.shape[-1], valid_samples=int(mask.sum().item()), channels=x.shape[0])
            if silence:
                return torch.zeros_like(x), mask
        def encoder(module, args, output):
            calls.append(1)
            if output[0].shape != (1, 50, 384):
                raise ValueError('expected native fifty Whisper tokens')
        handles = [instance.feature_extractor.register_forward_pre_hook(frontend),
                   instance.model.audio_encoder.register_forward_hook(encoder)]
        lm.generate = capture
        try:
            with torch.inference_mode(), torch.autocast(device_type=instance.device.type, enabled=False):
                try:
                    instance(audio=[record['audio']['path']], prompt=record['prompt'])
                except PrefixCaptured:
                    pass
        finally:
            if had:
                lm.generate = previous
            else:
                del lm.generate
            for h in handles:
                h.remove()
        if not captured or len(calls) != 1:
            raise ValueError('public native prefix/audio encoding was not captured exactly once')
        p, mask = captured['prefix'], captured['mask']
        actual = instance._tokenize(record['prompt_normalized'])['input_ids'][0].tolist()
        with torch.inference_mode():
            text = lm.get_input_embeddings()(torch.tensor([record['prompt_ids']], device=instance.device))
        if (actual != record['prompt_ids'] or p.shape != (1, record['readout']+1, 960)
                or p.dtype != torch.bfloat16 or not torch.isfinite(p).all()
                or mask.shape != p.shape[:2] or not bool((mask == 1).all())
                or not torch.equal(p[0, 0], instance.model.sep_token)
                or not torch.equal(p[0, 51], instance.model.sep_token)
                or not torch.equal(p[:, 52:], text)):
            raise ValueError('native prompt/audio50/SEP/text/BF16 prefix differs')
        captured['waveform'] = wave
        return captured

    def forward(self, value, observe=True):
        self.verify_parameters()
        trace, handles = [], []
        for i, layer in enumerate(self.lm.model.layers):
            handles.append(layer.register_forward_pre_hook(lambda m, a, i=i: trace.append(i)))
        observer = Observer(self.lm.model) if observe else None
        @contextmanager
        def optional():
            if observer is None:
                yield
            else:
                with observer:
                    yield
        try:
            with torch.inference_mode(), torch.autocast(device_type=self.instance.device.type, enabled=False), optional():
                out = self.lm.model(inputs_embeds=value['prefix'], attention_mask=value['mask'],
                                    use_cache=False, return_dict=True)
                logits = self.lm.lm_head(out.last_hidden_state[:, -1])[0].float().cpu()
            if trace != list(range(32)) or not torch.isfinite(logits).all():
                raise ValueError('invalid native layer trajectory/logits')
            mass = None
            if observe:
                if observer.trace != list(range(32)):
                    raise ValueError('incomplete attention capture')
                mass = torch.stack(observer.rows)
                if mass.shape != (32, 15) or not torch.isfinite(mass).all():
                    raise ValueError('invalid attention inventory')
            self.verify_parameters()
            return logits, mass
        finally:
            for h in handles:
                h.remove()

    def controls(self, value):
        plain, _ = self.forward(value, observe=False)
        observed, _ = self.forward(value)
        repeat, _ = self.forward(value, observe=False)
        return dict(policy='diagnostic_only_no_thresholds',
                    observer_max_abs=float((plain-observed).abs().max()),
                    observer_argmax_equal=bool(plain.argmax() == observed.argmax()),
                    repeat_max_abs=float((plain-repeat).abs().max()),
                    finite=True, layer_count=32, native_sdpa_preserved=True)

    def measure(self, record, value):
        logits, mass = self.forward(value)
        values = [None if token is None else float(logits[token]) for token in record['candidate_token_ids']]
        valid = [i for i, enabled in enumerate(record['choice_valid_mask']) if enabled]
        prediction = max(valid, key=lambda i: values[i])
        return dict(option_logits=values, prediction=prediction,
                    correct=int(prediction == record['gold_index']), audio_mass=mass.tolist(),
                    prefix_length=value['prefix'].shape[1], waveform=value['waveform'])
