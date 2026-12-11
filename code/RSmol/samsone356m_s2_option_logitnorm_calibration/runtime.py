"""Released model + fresh shared gate; original front once, three complete real codas."""
import json
from . import contract, io


def state_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    return io.digest({n: tensor_fingerprint(v) for n, v in model.state_dict().items()})


def construct(a, device='cpu'):
    import torch
    from .initialization import construct as released
    from .recurrent import install
    before = a.checkpoint.stat()
    instance, audit = released(a, device='cpu', dtype='float32')
    lm = instance.model.text_model.model
    lm.config.use_cache = False
    lm.gradient_checkpointing_disable()
    install(lm)
    instance.device = torch.device(device)
    instance.model.to(device=instance.device, dtype=torch.float32).eval().requires_grad_(False)
    after = a.checkpoint.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('released checkpoint changed during strict initialization')
    engine = Runtime(instance)
    audit.update(initialization='released_model_plus_fresh_zero_weight_minus2_bias_gate',
        state_sha256=state_digest(instance.model), text_config=lm.config.to_dict(),
        gate_parameters=sum(p.numel() for p in engine.decoder.shared_gate.parameters()),
        optimizer_created=False, checkpoint_state_restore='released_model_only',
        trained_gate_loaded=False, training_checkpoint_loaded=False,
        attention_backend=lm.config._attn_implementation)
    # The copied native constructor retains its CLI arguments in this audit.
    # Our CLI uses pathlib.Path; node/worker persist the complete audit as JSON.
    audit.update(text_model_dir=str(a.text_model_dir), whisper_dir=str(a.whisper_dir))
    return engine, io.stable(audit)


class Runtime:
    def __init__(self, instance):
        self.instance = instance
        self.lm = instance.model.text_model.model
        self.decoder = self.lm.model
        self.device = instance.device
        self.parameter_ids = {n: id(p) for n, p in instance.model.named_parameters()}
        self.verify()

    def verify(self):
        import torch
        from .recurrent import RecurrentDecoder
        model = self.instance.model
        if (not isinstance(self.decoder, RecurrentDecoder) or len(self.decoder.layers) != 32
                or self.lm.config.use_cache or self.decoder.gradient_checkpointing
                or any(m.training for m in model.modules())
                or any(p.requires_grad or p.grad is not None or p.dtype != torch.float32 for p in model.parameters())):
            raise ValueError('calibration requires fresh Loop32/eval/frozen/FP32/no-cache/no-grad')
        if self.parameter_ids != {n: id(p) for n, p in model.named_parameters()}:
            raise ValueError('Parameter objects changed')
        if model.text_model.embedding_layer.weight is not self.lm.lm_head.weight:
            raise ValueError('native tied embedding/head changed')
        gate = self.decoder.shared_gate.linear
        if not bool((gate.weight == 0).all()) or not bool((gate.bias == -2).all()):
            raise ValueError('phase one requires a freshly initialized gate, never a trained gate')

    def prefix(self, record):
        import torch
        from samsone_stage1.audio import load_audio
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        from .inputs import check_audio_stat
        check_audio_stat(record)
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            wave = load_audio(record['audio_path'], sample_rate=16000)
            wave, mask = self.instance.to_mono(wave, torch.ones_like(wave))
            wave, mask = self.instance.crop_or_pad(wave, mask)
            features = self.instance.feature_extractor(wave, mask)
            features = {k: v.to(self.device) for k, v in features.items()}
            model = self.instance.model
            audio, audio_mask = model.audio_encoder(features)
            if audio.shape != (1, 50, model.projector.input_embedding_dim):
                raise ValueError('native audio must contain exactly 50 tokens')
            projected, audio_mask = model.projector(audio, audio_mask)
            ids = torch.tensor([record['prompt_ids']], device=self.device, dtype=torch.long)
            empty = ids[:, :0]
            x, attention = model._combine_embeds_for_lm_input(projected, audio_mask,
                {AUDIO_TO_SAMPLE_ASSIGNMENT_KEY: torch.tensor([0], device=self.device)},
                model.text_model.get_embeddings_from_tokens(empty), empty,
                {'input_ids': ids}, model.text_model.get_embeddings_from_tokens(ids),
                torch.ones_like(ids), response_mask_batch=None, max_tokens=None)
        if x.shape != (1, record['readout'] + 1, self.lm.config.hidden_size) or not bool((attention == 1).all()):
            raise ValueError('native prompt-only embeddings/readout differ')
        return dict(inputs_embeds=x, attention_mask=attention)

    def extract(self, value, record, controls=False):
        import torch
        import numpy as np
        from transformers.models.llama.modeling_llama import create_causal_mask
        x, mask = value['inputs_embeds'], value['attention_mask']
        if (x.shape != (1, record['readout'] + 1, self.lm.config.hidden_size)
                or x.dtype != torch.float32 or not bool(torch.isfinite(x).all()) or not bool((mask == 1).all())):
            raise ValueError('invalid native FP32 readout input')
        trace, anchors, outputs, gate_after = [], [], [], []
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            positions = torch.arange(x.shape[1], device=x.device)
            ids = positions[None, :]
            causal = create_causal_mask(config=self.decoder.config, input_embeds=x,
                attention_mask=mask, cache_position=positions, past_key_values=None, position_ids=ids)
            rope = self.decoder.rotary_emb(x, ids)
            def block(h, physical, branch):
                trace.append((branch, physical))
                h = self.decoder.layers[physical](h, attention_mask=causal, position_ids=ids,
                    past_key_value=None, cache_position=positions, position_embeddings=rope)
                if h.shape != x.shape or h.dtype != torch.float32 or not bool(torch.isfinite(h).all()):
                    raise ValueError('invalid native block state')
                return h
            h = x
            for k in range(13):
                h = block(h, k, 'shared')
            for _ in range(3):
                previous = h
                for k in range(13, 25):
                    h = block(h, k, 'shared')
                h = self.decoder.shared_gate(h, previous)
                anchors.append(h); gate_after.append(len(trace))
            for t, h in enumerate(anchors):
                for k in range(25, 32):
                    h = block(h, k, contract.EXITS[t])
                z = self.lm.lm_head(self.decoder.norm(h)[:, record['readout']])[0]
                if z.shape != (contract.VOCAB,) or not bool(torch.isfinite(z).all()):
                    raise ValueError('invalid full-vocabulary output')
                outputs.append(z.cpu().numpy().copy())
            checks = {}
            if controls:
                native = self.lm.lm_head(self.decoder(**value, use_cache=False).last_hidden_state[:, record['readout']])[0]
                target = torch.from_numpy(outputs[2]).to(self.device)
                candidates = [v for v in record['candidate_token_ids'] if v is not None]
                checks['original_recurrent_T3'] = dict(exact=bool(torch.equal(native, target)),
                    max_abs_error=float((native-target).abs().max()), finite=bool(torch.isfinite(native).all()),
                    full_top1_equal=bool(native.argmax() == target.argmax()),
                    label_top1_equal=bool(native[candidates].argmax() == target[candidates].argmax()))
        if (len(trace) != 70 or gate_after != [25, 37, 49]
                or [k for branch, k in trace if branch == 'shared'] != list(contract.SCHEDULE[:49])):
            raise ValueError('49 shared / 21 coda / 70 block schedule differs')
        for name in contract.EXITS:
            if [k for branch, k in trace if branch == name] != list(range(25, 32)):
                raise ValueError('full native coda inventory differs')
        self.verify()
        status = 'READY' if all(c['finite'] and c['full_top1_equal'] and c['label_top1_equal'] for c in checks.values()) else 'REVIEW_REQUIRED'
        return np.stack(outputs), dict(shared_blocks=49, coda_blocks=21, total_formal_blocks=70,
            gate_after=gate_after, final_norm_calls=3, head_calls=3, controls=checks,
            extra_control_blocks=56 if controls else 0,
            numeric_control_policy='diagnostic_only_no_thresholds', scientific_status=status)
