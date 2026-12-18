"""FP32 native AudioLM with20 SPRI FFNs and native sequence masks."""
from __future__ import annotations

import torch
from torch import nn

from .moe import SPRIMoE
from .contract import TRACE
from .recurrent import RecurrentDecoder

EMBEDDING_ALIASES = {"audio_lm.text_model." + name for name in
                     ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")}
PROBE_RTOL, PROBE_ATOL = 1e-4, 1e-4


def trainable_name(name):
    return name.startswith(("audio_lm.projector.", "audio_lm.text_model.")) and name not in EMBEDDING_ALIASES


class TrainingModel(nn.Module):
    def __init__(self, audio_lm):
        super().__init__()
        self.audio_lm = audio_lm.float()
        self.context_limit = audio_lm.text_model.model.config.max_position_embeddings
        if type(self.context_limit) is not int or self.context_limit <= 52:
            raise ValueError("native LM context limit is invalid")
        audio_lm.requires_grad_(False)
        audio_lm.projector.requires_grad_(True)
        audio_lm.text_model.requires_grad_(True)
        # Native embedding and output head share this parameter; retain the
        # original tie and freeze both uses, as in the upstream freeze config.
        audio_lm.text_model.embedding_layer.weight.requires_grad_(False)
        audio_lm.text_model.model.config.use_cache = False
        audio_lm.text_model.model.gradient_checkpointing_disable()
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.
        for layer in audio_lm.text_model.model.model.layers:
            layer.self_attn.attention_dropout = 0.
        self.moes = [layer.mlp for layer in audio_lm.text_model.model.model.layers if isinstance(layer.mlp, SPRIMoE)]
        if len(self.moes) != 20:
            raise ValueError("exactly20 SPRI layers required")
        self._real = True
        self.diagnostics = False
        self._last_labels = None
        audio_lm.text_model.model.register_forward_pre_hook(self._capture, with_kwargs=True)
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        self.audio_lm.audio_encoder.eval()
        return self

    def audit(self):
        native = self.audio_lm
        if len(native.text_model.model.model.layers) != 30:
            raise ValueError("full native 30-layer LM required")
        if not isinstance(native.text_model.model.model, RecurrentDecoder):
            raise ValueError('shared dual-pass decoder required')
        counts = {"projector": 0, "lm": 0, "frozen": 0}
        for name, param in self.named_parameters():
            expected = trainable_name(name)
            if param.requires_grad != expected or param.dtype != torch.float32:
                raise ValueError(f"trainability/FP32 mismatch: {name}")
            role = "projector" if name.startswith("audio_lm.projector.") else "lm" if expected else "frozen"
            counts[role] += param.numel()
        if any(m.training for m in native.audio_encoder.modules()) or native.sep_token.requires_grad:
            raise ValueError("encoder must remain eval and SEP frozen")
        if native.text_model.model.config.use_cache or native.text_model.model.is_gradient_checkpointing:
            raise ValueError("training cache/recomputation policy changed")
        if native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight:
            raise ValueError("native embedding/head tie lost")
        if native.text_model.embedding_layer.weight.requires_grad:
            raise ValueError("native shared embedding/output head must stay frozen")
        return counts

    def _capture(self, module, args, kwargs):
        mask = kwargs["attention_mask"].bool()
        self._last_labels = kwargs.get("labels")
        decoder = self.audio_lm.text_model.model.model
        decoder.real = self._real
        decoder.collect_diagnostics = self.diagnostics

    def forward(self, batch, is_real=True):
        lengths = batch["post_audio_tokens_batch"]["attention_mask"].sum(-1) + 52
        if bool((lengths > self.context_limit).any()):
            raise ValueError(f"native LM context {self.context_limit} exceeded; truncation forbidden")
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("this route requires FP32 with autocast disabled")
        self._real = is_real
        try:
            # Native AudioLM slices if max_tokens is set. All records have
            # already been admitted against the real LM context; preserve them.
            output, mask = self.audio_lm(**batch, max_tokens=None)
            if output.logits.dtype != torch.float32 or output.loss.dtype != torch.float32:
                raise ValueError("native forward/loss must remain FP32")
            if not bool(torch.isfinite(output.loss)):
                raise ValueError("nonfinite native answer-only CE")
            count = self._last_labels[:, 1:].ne(-100).sum() * int(is_real)
            decoder = self.audio_lm.text_model.model.model
            values = decoder.records
            if len(values) != 40 or decoder.last_trace != TRACE:
                raise ValueError('exactly40 MoE calls and50 logical blocks required')
            result = {"ce_sum": output.loss*count, "answer_tokens": count.detach(),
                    "lb": torch.stack([v["lb"] for v in values]).mean(),
                    "z": torch.stack([v["z"] for v in values]).mean(),
                    "lb_by_pass": torch.stack([v['lb'] for v in values]).reshape(2,20).mean(1),
                    "z_by_pass": torch.stack([v['z'] for v in values]).reshape(2,20).mean(1),
                    "counts": torch.stack([v["counts"] for v in values]).reshape(2,20,4),
                    "tokens": torch.stack([v["tokens"] for v in values]).reshape(2,20),
                    "entropy_sum": torch.stack([v["entropy_sum"] for v in values]).reshape(2,20)}
            result.update({key: torch.stack([v[key] for v in values]).reshape(2,20)
                           for key in ("logit_span_sum", "logit_min", "logit_max")})
            if self.diagnostics:
                with torch.no_grad():
                    losses = torch.nn.functional.cross_entropy(output.logits[:, :-1].transpose(1,2),
                        self._last_labels[:, 1:], reduction="none", ignore_index=-100)
                    result["sample_ce_sum"] = losses.sum(-1)*int(is_real)
                    result["sample_answer_tokens"] = self._last_labels[:, 1:].ne(-100).sum(-1)*int(is_real)
                pairs = []
                for a,b in zip(values[:20],values[20:]):
                    matches = (a['top'][:,:,None] == b['top'][:,None,:]).any(-1).sum(-1)
                    pairs.append(torch.stack(((matches == 2).sum(),(matches == 1).sum(),(matches == 0).sum())))
                result.update(branch_squares=torch.stack([v['branch_squares'] for v in values]).reshape(2,20,2),
                              gates=torch.stack(decoder.gate_records), routing_overlap=torch.stack(pairs))
            return result
        finally:
            self._real = True
            self._last_labels = None
            decoder = self.audio_lm.text_model.model.model
            decoder.clear_records(); decoder.real = True; decoder.collect_diagnostics = False


def build(args, device):
    from .initialization import load_model
    return load_model(args, device)


def parameter_role(name, param):
    if '.loop_adapters.' in name or name.endswith('.loop_step_emb'):
        return 'adapter_decay' if name.endswith('gate.weight') else 'adapter_no_decay'
    if ".mlp.router." in name:
        return "router"
    if ".mlp.experts." in name:
        return "routed_down" if ".down_proj." in name else "routed_gate_up"
    return "backbone_no_decay" if param.ndim < 2 or name.endswith(".bias") else "backbone_decay"


def active_parameter(name, param, phase_b=True):
    return param.requires_grad


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items()
                   if not trainable_name(n)})


def gradient_audit(model, detailed=False, phase_b=True):
    gradients, roles = [], {"projector": 0., **{f"layer{i}": 0. for i in range(30)}}
    for name, param in model.named_parameters():
        if not active_parameter(name, param, phase_b):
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
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise ValueError("nonfinite gradient norm; optimizer not advanced")
    if detailed and not all(value > 0 for value in roles.values()):
        raise ValueError(f"projector/all30 layers need nonzero task gradients: {roles}")
    return {"l2": float(norm), "dtype": "float32", "roles": roles if detailed else None}


def _probe_logits_close(actual, expected, *, check):
    """FP32 numerical agreement, including finite checks and recorded error bounds.

    Changing future tokens can change expert dispatch sizes and GEMM kernels.
    Causal independence therefore does not imply bitwise-identical CUDA logits.
    """
    if actual.shape != expected.shape or actual.dtype != torch.float32 or expected.dtype != torch.float32:
        raise ValueError(f"{check}: expected shape-matched FP32 logits")
    if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
        raise ValueError(f"{check}: nonfinite logits")
    error = (actual-expected).abs()
    tolerance = PROBE_ATOL + PROBE_RTOL*expected.abs()
    report = {"rtol": PROBE_RTOL, "atol": PROBE_ATOL, "compared_logits": actual.numel(),
              "max_absolute_error": float(error.max()),
              "max_tolerance_fraction": float((error/tolerance).max())}
    torch.testing.assert_close(actual, expected, rtol=PROBE_RTOL, atol=PROBE_ATOL,
        msg=lambda message: f"{check}: {report}\n{message}")
    return report


def source_probe(model, batch):
    """Native training labels/prefix/causality audit on a real source sample."""
    native, captured, trace = model.audio_lm, {}, []
    lm = native.text_model.model
    def capture(_module, _args, kwargs):
        captured.update({k: v.detach().clone() for k, v in kwargs.items() if torch.is_tensor(v)})
    handles = [lm.register_forward_pre_hook(capture, with_kwargs=True)]
    handles += [layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i))
                for i, layer in enumerate(lm.model.layers)]
    try:
        with torch.no_grad():
            parts = model(batch)
            loss = parts["ce_sum"] / parts["answer_tokens"]
    finally:
        for handle in handles:
            handle.remove()
    trace = list(lm.model.last_trace)
    if trace != TRACE:
        raise ValueError("logical50 layer trajectory differs")
    labels, embeddings, mask = (captured[k] for k in ("labels", "inputs_embeds", "attention_mask"))
    comparisons = []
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
            prefix_check = _probe_logits_close(first, whole[:, start-1], check="prefix_vs_full")
            if not torch.equal(first.argmax(-1), whole[:, start-1].argmax(-1)):
                raise ValueError("training/inference first-token argmax mismatch")
            altered = embeddings[i:i+1, :length].clone()
            altered[:, start+1:] = 0
            future = lm(inputs_embeds=altered, attention_mask=mask[i:i+1, :length], use_cache=False).logits
            future_check = _probe_logits_close(future[:, :start+1], whole[:, :start+1],
                                               check="future_perturbation")
            comparisons.append({"sample_in_batch": i, "sequence_tokens": length,
                                "prefix_vs_full": prefix_check, "future_perturbation": future_check})
    lm.model.clear_records()
    return {"loss": float(loss), "sequence_tokens": int(labels.shape[1]), "layer_trace": trace,
            "native_labels_eos_sep": "PASS", "prefix_logits_and_future_causality": "PASS",
            "logit_comparisons": comparisons}
