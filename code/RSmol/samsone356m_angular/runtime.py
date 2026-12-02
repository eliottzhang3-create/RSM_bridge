"""Native public prefix and read-only last-position raw32-block boundaries."""
import math
import torch
from . import config, model, native_inputs as inputs


class PrefixCaptured(Exception):
    pass


def load(args, device='cuda:0'):
    instance, audit = model.construct(args, device=device, dtype='bfloat16')
    rt = Runtime(instance)
    if len(rt.original) != config.LAYERS or rt.lm.config.hidden_size != config.HIDDEN:
        raise ValueError('original complete32-layer width960 checkpoint required')
    return rt, audit


class Runtime:
    def __init__(self, instance, audio_tokens=50):
        self.instance = instance
        self.lm = instance.model.text_model.model
        self.original = tuple(self.lm.model.layers)
        self.audio_tokens, self.text_start = audio_tokens, audio_tokens+2
        self.device, self.dtype = instance.device, instance.dtype

    def prefix(self, record):
        """Stop the unmodified public native API immediately before generation."""
        captured = {}
        def capture(**kwargs):
            captured.update(prefix=kwargs['inputs_embeds'].detach().cpu().clone(),
                            mask=kwargs['attention_mask'].detach().cpu().clone())
            raise PrefixCaptured()
        had = 'generate' in self.lm.__dict__
        old = self.lm.__dict__.get('generate')
        self.lm.generate = capture
        try:
            with inputs.paths(record) as paths, torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
                try: self.instance(audio=paths, prompt=record['base_prompt'])
                except PrefixCaptured: pass
        finally:
            if had: self.lm.generate = old
            else: del self.lm.generate
        tokens = self.instance._tokenize(record['prompt_normalized'])
        if tokens['input_ids'][0].cpu().tolist() != record['prompt_ids']:
            raise ValueError('native prompt IDs differ from frozen input')
        p, m = captured['prefix'], captured['mask']
        if (p.shape != (1, self.text_start+len(record['prompt_ids']), self.lm.config.hidden_size)
                or p.dtype != self.dtype or m.shape != p.shape[:2] or not bool((m == 1).all())
                or not bool(torch.isfinite(p).all())):
            raise ValueError('invalid native compact prefix/mask/dtype')
        with torch.inference_mode():
            sep = self.instance.model.sep_token.detach().cpu()
            text = self.lm.get_input_embeddings()(torch.tensor([record['prompt_ids']], device=self.device)).cpu()
        if not (torch.equal(p[0, 0], sep) and torch.equal(p[0, self.text_start-1], sep)
                and torch.equal(p[:, self.text_start:], text)):
            raise ValueError('native SEP/text prefix positions differ')
        return captured

    def forward(self, value, *, use_cache=False):
        prefix, mask = value['prefix'].to(self.device), value['mask'].to(self.device)
        if prefix.dtype != self.dtype or tuple(self.lm.model.layers) != self.original:
            raise ValueError('resident BF16 prefix or original physical route differs')
        trace, handles = [], []
        def observe(index):
            def hook(_module, _args, output):
                h = output[0] if isinstance(output, tuple) else output
                if h.shape != prefix.shape or h.dtype != self.dtype or not bool(torch.isfinite(h).all()):
                    raise ValueError('raw block output shape/dtype/values differ')
                trace.append(index)
            return hook
        for i, layer in enumerate(self.original, 1):
            handles.append(layer.register_forward_hook(observe(i)))
        try:
            with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
                output = self.lm(inputs_embeds=prefix, attention_mask=mask, use_cache=use_cache, return_dict=True)
                logits = output.logits[0, -1].detach().cpu().contiguous()
            if (trace != list(range(1, config.LAYERS+1)) or logits.shape != (self.lm.config.vocab_size,)
                    or logits.dtype != self.dtype or not bool(torch.isfinite(logits).all())):
                raise ValueError('complete32-layer execution/BF16 logits differ')
            return logits, None
        finally:
            for handle in handles: handle.remove()

    def boundaries(self, value):
        captured, order, handles, norm_calls = [], [], [], []
        shape = value['prefix'].shape
        def before(index):
            def hook(_module, args, kwargs):
                h = args[0] if args else kwargs['hidden_states']
                if h.shape != shape or h.dtype != self.dtype or not bool(torch.isfinite(h).all()):
                    raise ValueError('physical layer input shape/dtype/values differ')
                captured.append(h[0, -1].detach().cpu().clone()); order.append(index)
            return hook
        def after_last(_module, _args, output):
            h = output[0] if isinstance(output, tuple) else output
            captured.append(h[0, -1].detach().cpu().clone())
        def before_norm(_module, args):
            norm_calls.append(args[0][0, -1].detach().cpu().clone())
        for i, layer in enumerate(self.original, 1):
            handles.append(layer.register_forward_pre_hook(before(i), with_kwargs=True))
        handles.append(self.original[-1].register_forward_hook(after_last))
        handles.append(self.lm.model.norm.register_forward_pre_hook(before_norm))
        try:
            logits, _ = self.forward(value)
            if order != list(range(1, config.LAYERS+1)) or len(captured) != config.BOUNDARIES or len(norm_calls) != 1:
                raise ValueError('raw boundary traversal or final norm count differs')
            states = torch.stack(captured)
            if (states.dtype != torch.bfloat16 or not torch.equal(states[0], value['prefix'][0, -1])
                    or not torch.equal(states[-1], norm_calls[0])):
                raise ValueError('h0 or h32 differs from actual input/pre-final-norm boundary')
            return logits, states
        finally:
            for handle in handles: handle.remove()

    def controls_boundaries(self, value):
        base, _ = self.forward(value)
        cached, _ = self.forward(value, use_cache=True)
        observed, states = self.boundaries(value)
        again, repeat = self.boundaries(value)
        if not (torch.equal(base, cached) and torch.equal(base, observed)
                and torch.equal(observed, again) and torch.equal(states, repeat)):
            raise ValueError('read-only capture/cache/recapture controls failed')
        return dict(status='PASS', capture_logits_equal=True, cache_prefill_equal=True,
                    recapture_equal=True, h0_equals_native_embedding=True, h32_equals_final_norm_input=True,
                    boundaries=config.BOUNDARIES, resident_dtype=str(self.dtype), capture_dtype=str(states.dtype))


def decision(record, logits):
    """Original full-vocabulary FP32 logsoftmax and FP64 exp; no generation."""
    if logits.ndim != 1 or not bool(torch.isfinite(logits).all()): raise ValueError('invalid full-vocabulary logits')
    logp = logits.float().log_softmax(-1)
    scores = [float(logp[i]) if valid else None for i, valid in zip(record['candidate_token_ids'], record['choice_valid_mask'])]
    pred = max((i for i, s in enumerate(scores) if s is not None), key=lambda i: scores[i])
    gold = record['gold_index']
    return dict(logprobs=scores, probabilities=[math.exp(s) if s is not None else None for s in scores],
                predicted_index=pred, correct=gold is not None and pred == gold,
                gold_probability=math.exp(scores[gold]) if gold is not None else None)
