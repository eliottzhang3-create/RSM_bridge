"""FP32 trainability around the unchanged native AudioLM training forward."""
from __future__ import annotations

import torch
from torch import nn

from .contract import TRACE, ROUTER_INIT_BIAS

EMBEDDING_ALIASES = {"audio_lm.text_model." + name for name in
                     ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")}


def trainable_name(name):
    return name.startswith(("audio_lm.projector.", "audio_lm.text_model.")) and name not in EMBEDDING_ALIASES


class TrainingModel(nn.Module):
    def __init__(self, audio_lm, *, _source_transfer_only=False):
        super().__init__()
        self.audio_lm = audio_lm.float()
        self._source_transfer_only = bool(_source_transfer_only)
        if not self._source_transfer_only:
            from .recurrent import install_output_projection
            install_output_projection(audio_lm.text_model.model.model)
        self.context_limit = audio_lm.text_model.model.config.max_position_embeddings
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
        self.train()
        self.audit()

    def finish_source_transfer(self):
        if not self._source_transfer_only:
            raise ValueError('output branch can only be added once, after original Stage1 transfer')
        from .recurrent import install_output_projection
        install_output_projection(self.audio_lm.text_model.model.model)
        self._source_transfer_only = False
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        self.audio_lm.audio_encoder.eval()
        return self

    def audit(self):
        native = self.audio_lm
        if len(native.text_model.model.model.layers) != 32:
            raise ValueError("full native 32-layer LM required")
        counts = {"projector": 0, "lm": 0, "frozen": 0}
        core = native.text_model.model.model
        if set(core.routers) != set(ROUTER_INIT_BIAS) or len({id(r) for r in core.routers.values()}) != 6:
            raise ValueError("six independent MeSH routers required")
        if core.config.hidden_size == 960 and sum(p.numel() for p in core.routers.parameters()) != 28830:
            raise ValueError("production router parameter count differs")
        from .recurrent import MeshDecoder
        if type(core) is not MeshDecoder:
            raise ValueError('requires this isolated final-read MeSH decoder')
        projection = getattr(core, 'final_read_output', None)
        if self._source_transfer_only:
            if projection is not None:
                raise ValueError('source transfer must precede U installation')
        elif (not isinstance(projection, nn.Linear) or projection.bias is not None
              or tuple(projection.weight.shape) != (5, core.config.hidden_size)
              or not projection.weight.requires_grad):
            raise ValueError('final read requires trainable bias-free U[5,hidden]')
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

    def forward(self, batch, is_real=True):
        # All encoder params and feature inputs have requires_grad=False, so
        # native encoder execution creates no autograd graph. Projector/LM do.
        if self._source_transfer_only:
            raise ValueError("finish Stage1 transfer and U installation before forward")
        lengths = batch["post_audio_tokens_batch"]["attention_mask"].sum(-1) + 52
        if bool((lengths > self.context_limit).any()):
            raise ValueError("native context exceeded; truncation forbidden")
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("this route requires FP32 with autocast disabled")
        core = self.audio_lm.text_model.model.model
        core.record_real = bool(is_real)
        try:
            output, _ = self.audio_lm(**batch, max_tokens=None)
        finally:
            core.record_real = True
        if output.logits.dtype != torch.float32 or output.loss.dtype != torch.float32:
            raise ValueError("native forward/loss must remain FP32")
        if not bool(torch.isfinite(output.loss)):
            raise ValueError("nonfinite native answer-only CE")
        return output.loss


def build(args, device):
    from types import SimpleNamespace
    from .initialization import construct
    from .contract import PUBLISHED_SHA256, identity
    from .recurrent import install
    from .stage1_source import restore_stage1
    base_identity = identity(args.base_checkpoint)
    if base_identity["sha256"] != PUBLISHED_SHA256:
        raise ValueError("expected original published Samsone356M content SHA256")
    options = SimpleNamespace(**dict(vars(args), checkpoint=args.base_checkpoint))
    instance, audit = construct(options, device="cpu", dtype="float32")
    if audit["checkpoint_sha256"] != PUBLISHED_SHA256 or identity(args.base_checkpoint) != base_identity:
        raise ValueError("published reference changed during construction")
    core = install(instance.model.text_model.model)
    audit.update(mesh_physical_layers=32, mesh_logical_layers=47,
                 mesh_added_parameters=sum(p.numel() for p in core.routers.parameters()),
                 inherited_parameter_objects_and_values_preserved=True)
    model = TrainingModel(instance.model, _source_transfer_only=True)
    transfer = restore_stage1(model, args.checkpoint)
    model.finish_source_transfer()
    audit.update(mesh_added_parameters=sum(p.numel() for p in core.routers.parameters())+core.final_read_output.weight.numel(),
                 output_projection_parameters=core.final_read_output.weight.numel(),
                 output_projection_initialization="zero after strict original Stage1 inheritance",
                 output_projection_zero=not bool(core.final_read_output.weight.count_nonzero()))
    audit.update(stage1_transfer=transfer, base_checkpoint_sha256=audit["checkpoint_sha256"],
                 checkpoint_sha256=transfer["source_identity"]["sha256"], base_identity=base_identity,
                 optimizer_created=False)
    model = model.to(device)
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items()
                   if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    gradients, roles = [], {"projector": 0., "final_norm": 0., **{f"layer{i}": 0. for i in range(32)},
                           **{f"router_{name}": 0. for name in ROUTER_INIT_BIAS}, "final_read_output": 0.}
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
            elif ".final_read_output." in name:
                roles["final_read_output"] += norm
            elif ".routers." in name:
                roles["router_" + name.split(".routers.", 1)[1].split(".")[0]] += norm
            elif ".model.norm." in name:
                roles["final_norm"] += norm
            elif ".model.layers." in name:
                roles["layer" + name.split(".model.layers.", 1)[1].split(".")[0]] += norm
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
    handles = [lm.register_forward_pre_hook(capture, with_kwargs=True)]
    handles += [layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i))
                for i, layer in enumerate(lm.model.layers)]
    try:
        with torch.no_grad():
            loss = model(batch)
    finally:
        for handle in handles:
            handle.remove()
    if trace != list(TRACE):
        raise ValueError("MeSH47 trajectory differs")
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
            altered = embeddings[i:i+1, :length].clone()
            altered[:, start+1:] = 0
            future = lm(inputs_embeds=altered, attention_mask=mask[i:i+1, :length], use_cache=False).logits
            torch.testing.assert_close(future[:, :start+1], whole[:, :start+1], rtol=1e-4, atol=1e-4)
    return {"loss": float(loss), "sequence_tokens": int(labels.shape[1]), "layer_trace": trace,
            "native_labels_eos_sep": "PASS", "prefix_logits_and_future_causality": "PASS"}


def parameter_role(name, param):
    if ".routers.read_final." in name or ".final_read_output." in name:
        return "read_final"
    if ".routers." in name:
        return "router"
    prefix = "projector" if name.startswith("audio_lm.projector.") else "lm"
    return prefix + ("_no_decay" if param.ndim < 2 or name.endswith(".bias") else "_decay")
