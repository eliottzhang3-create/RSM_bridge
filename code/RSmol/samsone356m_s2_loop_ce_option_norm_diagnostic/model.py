"""FP32 native AudioLM sequence/loss around the isolated recurrent decoder."""
from __future__ import annotations

import torch
from torch import nn

from .contract import MAX_TOKENS, SCHEDULE
from .recurrent import RecurrentDecoder, install

EMBEDDING_ALIASES = {"audio_lm.text_model." + name for name in
                     ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")}


def trainable_name(name):
    return name.startswith(("audio_lm.projector.", "audio_lm.text_model.")) and name not in EMBEDDING_ALIASES


def parameter_group(name):
    if not trainable_name(name):
        return "frozen"
    if ".shared_gate." in name:
        return "gate"
    return "other"


class TrainingModel(nn.Module):
    def __init__(self, audio_lm):
        super().__init__()
        self.audio_lm = audio_lm.float()
        audio_lm.requires_grad_(False)
        audio_lm.projector.requires_grad_(True)
        audio_lm.text_model.requires_grad_(True)
        # Native embedding and output head share this parameter; retain the
        # original tie and freeze both uses, as in the upstream freeze config.
        audio_lm.text_model.embedding_layer.weight.requires_grad_(False)
        audio_lm.text_model.model.config.use_cache = False
        audio_lm.text_model.model.gradient_checkpointing_disable()
        install(audio_lm.text_model.model)
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        self.audio_lm.audio_encoder.eval()
        return self

    def audit(self):
        native = self.audio_lm
        if len(native.text_model.model.model.layers) != 32:
            raise ValueError("full native 32-layer LM required")
        counts = {"projector": 0, "lm": 0, "gate": 0, "frozen": 0}
        for name, param in self.named_parameters():
            expected = trainable_name(name)
            if param.requires_grad != expected or param.dtype != torch.float32:
                raise ValueError(f"trainability/FP32 mismatch: {name}")
            role = ("gate" if parameter_group(name) == "gate" else
                    "projector" if name.startswith("audio_lm.projector.") else "lm" if expected else "frozen")
            counts[role] += param.numel()
        decoder = native.text_model.model.model
        width = native.text_model.model.config.hidden_size
        if (not isinstance(decoder, RecurrentDecoder) or len({id(x) for x in decoder.layers}) != 32
                or counts["gate"] != 2*width*width+width
                or decoder.shared_gate.linear.weight.shape != (width, 2*width)
                or any(layer.self_attn.layer_idx != i for i, layer in enumerate(decoder.layers))):
            raise ValueError("recurrent module/gate/physical layer identity changed")
        if any(m.training for m in native.audio_encoder.modules()) or native.sep_token.requires_grad:
            raise ValueError("encoder must remain eval and SEP frozen")
        if native.text_model.model.config.use_cache or native.text_model.model.is_gradient_checkpointing:
            raise ValueError("training cache/recomputation policy changed")
        if native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight:
            raise ValueError("native embedding/head tie lost")
        if native.text_model.embedding_layer.weight.requires_grad:
            raise ValueError("native shared embedding/output head must stay frozen")
        return counts

    def forward(self, batch):
        # All encoder params and feature inputs have requires_grad=False, so
        # native encoder execution creates no autograd graph. Projector/LM do.
        lengths = batch["post_audio_tokens_batch"]["attention_mask"].sum(-1) + 52
        if bool((lengths > MAX_TOKENS).any()):
            raise ValueError("native 500-token bound exceeded; truncation forbidden")
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("this route requires FP32 with autocast disabled")
        from samsone356m_option_norm_diagnostic.observe import observation
        native_batch = {k: v for k, v in batch.items() if k not in ('option_token_ids', 'gold_option_mask')}
        with observation(self, batch, recurrent=True) as observer:
            output, _ = self.audio_lm(**native_batch, max_tokens=MAX_TOKENS)
            if observer is not None:
                observer.finish(output)
        if output.logits.dtype != torch.float32 or output.loss.dtype != torch.float32:
            raise ValueError("native forward/loss must remain FP32")
        if not bool(torch.isfinite(output.loss)):
            raise ValueError("nonfinite native answer-only CE")
        return output.loss


def build(args, device):
    from .initialization import construct
    instance, audit = construct(args, device="cpu", dtype="float32")
    model = TrainingModel(instance.model)
    from samsone356m_option_norm_diagnostic.restore import restore_source
    audit = {**audit, 'source': restore_source(model, args, 'loop_ce', audit)}
    model = model.to(device)
    audit = {**audit, "recurrence": "L14-25 x3, shared concat channel gate on all three passes",
             "logical_layers": 56, "gate_parameters": 1844160, "trainability": model.audit()}
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items()
                   if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    gradients, roles = [], {"projector": 0., "gate_weight": 0., "gate_bias": 0., "final_norm": 0.,
                            **{f"layer{i}": 0. for i in range(32)}}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:
                raise ValueError(f"frozen parameter acquired a gradient: {name}")
            continue
        if param.grad is None or param.grad.dtype != torch.float32:
            raise ValueError(f"missing/non-FP32 trainable gradient: {name}")
        gradients.append(param.grad)
        if detailed:
            norm = float(torch.linalg.vector_norm(param.grad))
            if name.startswith("audio_lm.projector."):
                roles["projector"] += norm
            elif ".model.layers." in name:
                roles["layer" + name.split(".model.layers.", 1)[1].split(".")[0]] += norm
            elif ".shared_gate.linear." in name:
                roles["gate_" + name.rsplit(".", 1)[1]] += norm
            elif ".model.norm." in name:
                roles["final_norm"] += norm
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise ValueError("nonfinite gradient norm; optimizer not advanced")
    if detailed and not all(value > 0 for value in roles.values()):
        raise ValueError(f"projector/all32 layers need nonzero task gradients: {roles}")
    return {"l2": float(norm), "dtype": "float32", "roles": roles if detailed else None}


def source_probe(model, batch):
    """Native training labels/prefix/causality audit on a real source sample."""
    native, captured, trace = model.audio_lm, {}, []
    lm = native.text_model.model
    def capture(_module, _args, kwargs):
        captured.update({k: v.detach().clone() for k, v in kwargs.items() if torch.is_tensor(v)})
    gate_summaries = []
    def observe_gate(module, values, output):
        candidate, previous = values
        value = torch.sigmoid(module.linear(torch.cat((candidate, previous), dim=-1)))
        gate_summaries.append({"pass": len(gate_summaries)+1, "shape": list(value.shape),
            "mean": float(value.mean()), "min": float(value.min()), "max": float(value.max())})
    handles = [lm.register_forward_pre_hook(capture, with_kwargs=True)]
    handles += [lm.model.shared_gate.register_forward_hook(observe_gate)]
    handles += [layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i))
                for i, layer in enumerate(lm.model.layers)]
    try:
        with torch.no_grad():
            loss = model(batch)
    finally:
        for handle in handles:
            handle.remove()
    if (trace != list(SCHEDULE) or lm.model.last_gate_trace != (1, 2, 3)
            or lm.model.last_final_norm_calls != 1):
        raise ValueError("recurrent 56-layer/three-gate trajectory differs")
    labels, embeddings, mask = (captured[k] for k in ("labels", "inputs_embeds", "attention_mask"))
    for i in range(labels.shape[0]):
        length = int(mask[i].sum())
        response = batch["response_mask_batch"][i].bool()
        gold = batch["post_audio_tokens_batch"]["input_ids"][i][response]
        start = length - gold.numel()
        if (start < 52 or labels[i, :start].ne(-100).any() or labels[i, length:].ne(-100).any()
                or not torch.equal(labels[i, start:length], gold) or int(gold[-1]) != 0
                or not torch.equal(embeddings[i, 0], native.sep_token)
                or not torch.equal(embeddings[i, 51], native.sep_token)):
            raise ValueError("native sequence/response labels/SEP/EOS mismatch")
        prefix = embeddings[i:i+1, :start]
        with torch.no_grad():
            whole = lm(inputs_embeds=embeddings[i:i+1, :length], attention_mask=mask[i:i+1, :length], use_cache=False).logits
            first = lm(inputs_embeds=prefix, attention_mask=mask[i:i+1, :start], use_cache=False).logits[:, -1]
            torch.testing.assert_close(first, whole[:, start-1], rtol=1e-4, atol=1e-4)
            if not torch.equal(first.argmax(-1), whole[:, start-1].argmax(-1)):
                raise ValueError("training/inference first-token argmax mismatch")
            if gold.numel() > 1:
                second = lm(inputs_embeds=embeddings[i:i+1, :start+1],
                    attention_mask=mask[i:i+1, :start+1], use_cache=False).logits[:, -1]
                torch.testing.assert_close(second, whole[:, start], rtol=1e-4, atol=1e-4)
                if not torch.equal(second.argmax(-1), whole[:, start].argmax(-1)):
                    raise ValueError("training/inference second-token argmax mismatch")
            altered = embeddings[i:i+1, :length].clone()
            altered[:, start+1:] = 0
            future = lm(inputs_embeds=altered, attention_mask=mask[i:i+1, :length], use_cache=False).logits
            torch.testing.assert_close(future[:, :start+1], whole[:, :start+1], rtol=0, atol=0)
    return {"loss": float(loss), "sequence_tokens": int(labels.shape[1]), "layer_trace": trace,
            "gate_trace": list(lm.model.last_gate_trace), "final_norm_calls": 1,
            "gate_summaries": gate_summaries,
            "native_labels_eos_sep": "PASS", "prefix_logits_and_future_causality": "PASS"}
