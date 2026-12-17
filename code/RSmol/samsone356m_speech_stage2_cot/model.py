"""FP32 trainability around the unchanged native AudioLM training forward."""
from __future__ import annotations

import json
import re
import torch
from torch import nn

from .contract import MAX_TOKENS, TASKS, PROMPT, AUDIO_LAYER_INDICES, PARAM_GROUPS, ROOT

EMBEDDING_ALIASES = {"audio_lm.text_model." + name for name in
                     ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")}


AUDIO_PREFIX = "audio_lm.audio_encoder.encoder.encoder.layers."


def parameter_group(name):
    if any(name.startswith(f"{AUDIO_PREFIX}{i}.") for i in AUDIO_LAYER_INDICES):
        return "audio_last2"
    if name.startswith(("audio_lm.projector.", "audio_lm.text_model.")) and name not in EMBEDDING_ALIASES:
        return "main"
    return None


def trainable_name(name):
    return parameter_group(name) is not None


def whisper_encoder(native):
    from transformers.models.whisper.modeling_whisper import WhisperEncoder
    encoder = native.audio_encoder.encoder.encoder
    if not isinstance(encoder, WhisperEncoder) or len(encoder.layers) != 4:
        raise ValueError("partial audio training requires the actual four-block WhisperEncoder")
    return encoder


def optimizer_groups(model):
    groups, seen = {key: [] for key in PARAM_GROUPS}, set()
    for name, parameter in model.named_parameters():
        group = parameter_group(name)
        if parameter.requires_grad != (group is not None):
            raise ValueError(f"optimizer trainability inventory differs: {name}")
        if group is not None:
            if id(parameter) in seen:
                raise ValueError("duplicate trainable optimizer parameter")
            seen.add(id(parameter))
            groups[group].append(parameter)
    if not all(groups.values()):
        raise ValueError("both main and audio_last2 optimizer groups must be nonempty")
    return [{"name": name, "params": groups[name]} for name in PARAM_GROUPS]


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
        encoder = whisper_encoder(audio_lm)
        encoder.gradient_checkpointing = False
        encoder.dropout = encoder.layerdrop = 0.
        for field in ("dropout", "attention_dropout", "activation_dropout", "encoder_layerdrop"):
            setattr(encoder.config, field, 0.)
        for index in AUDIO_LAYER_INDICES:
            encoder.layers[index].requires_grad_(True)
            # HF Whisper uses float-valued functional dropout, not nn.Dropout.
            encoder.layers[index].dropout = encoder.layers[index].activation_dropout = 0.
            encoder.layers[index].self_attn.dropout = 0.
        for module in audio_lm.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.
        audio_lm.text_model.model.config.attention_dropout = 0.
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        self.audio_lm.audio_encoder.eval()
        for index in AUDIO_LAYER_INDICES:
            whisper_encoder(self.audio_lm).layers[index].train(mode)
        return self

    def audit(self):
        native = self.audio_lm
        if len(native.text_model.model.model.layers) != 32:
            raise ValueError("full native 32-layer LM required")
        counts = {"projector": 0, "lm": 0, "audio_last2": 0, "frozen": 0}
        for name, param in self.named_parameters():
            expected = trainable_name(name)
            if param.requires_grad != expected or param.dtype != torch.float32:
                raise ValueError(f"trainability/FP32 mismatch: {name}")
            role = ("audio_last2" if parameter_group(name) == "audio_last2" else "projector" if name.startswith("audio_lm.projector.")
                    else "lm" if expected else "frozen")
            counts[role] += param.numel()
        encoder = whisper_encoder(native)
        for name, module in native.audio_encoder.named_modules():
            active = any(name == f"encoder.encoder.layers.{i}" or name.startswith(f"encoder.encoder.layers.{i}.") for i in AUDIO_LAYER_INDICES)
            if module.training != (self.training and active):
                raise ValueError(f"partial Whisper train/eval mode differs: {name}")
        if (native.sep_token.requires_grad or encoder.gradient_checkpointing or encoder.layerdrop != 0.
                or encoder.dropout != 0. or any(p.requires_grad for p in encoder.layer_norm.parameters())):
            raise ValueError("Whisper output norm/SEP must stay frozen; dropout/layerdrop/checkpointing disabled")
        for index in AUDIO_LAYER_INDICES:
            layer = encoder.layers[index]
            if layer.dropout != 0. or layer.activation_dropout != 0. or layer.self_attn.dropout != 0.:
                raise ValueError("Whisper functional dropout must stay zero")
        if native.text_model.model.config.use_cache or native.text_model.model.is_gradient_checkpointing:
            raise ValueError("training cache/recomputation policy changed")
        if native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight:
            raise ValueError("native embedding/head tie lost")
        if native.text_model.embedding_layer.weight.requires_grad:
            raise ValueError("native shared embedding/output head must stay frozen")
        if any(m.p != 0. for m in native.modules() if isinstance(m, nn.Dropout)) or native.text_model.model.config.attention_dropout != 0.:
            raise ValueError("speech Stage-1 requires dropout=0 throughout")
        return counts

    def forward(self, batch):
        # Frozen conv/blocks0,1 have no graph; blocks2,3, frozen output norm,
        # pooling, projector and LM retain the native gradient path. No detach.
        lengths = batch["post_audio_tokens_batch"]["attention_mask"].sum(-1) + 52
        if bool((lengths > MAX_TOKENS).any()):
            raise ValueError("native 1024-token bound exceeded; truncation forbidden")
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("this route requires FP32 with autocast disabled")
        output, _ = self.audio_lm(**{k: v for k, v in batch.items() if k != "task_ids"}, max_tokens=MAX_TOKENS)
        if output.logits.dtype != torch.float32 or output.loss.dtype != torch.float32:
            raise ValueError("native forward/loss must remain FP32")
        if not bool(torch.isfinite(output.loss)):
            raise ValueError("nonfinite native answer-only CE")
        # Monitoring only: native output.loss remains the unchanged HF objective.
        # Reconstruct answer positions from the sealed mask for per-task sums.
        with torch.no_grad():
            labels = torch.full(output.logits.shape[:2], -100, device=output.logits.device, dtype=torch.long)
            tokens = batch["post_audio_tokens_batch"]["input_ids"]
            mask = batch["response_mask_batch"].bool()
            for i in range(tokens.shape[0]):
                gold = tokens[i][mask[i]]
                length = int(lengths[i])
                labels[i, length - gold.numel():length] = gold
            losses = torch.nn.functional.cross_entropy(output.logits[:, :-1].reshape(-1, output.logits.shape[-1]),
                labels[:, 1:].reshape(-1), reduction="none", ignore_index=-100).reshape(labels.shape[0], -1)
            valid = labels[:, 1:].ne(-100)
            stats = torch.zeros(len(TASKS), 3, device=output.logits.device, dtype=torch.float64)
            for task in range(len(TASKS)):
                selected = batch["task_ids"] == task
                stats[task, 0] = losses[selected].sum()
                stats[task, 1] = valid[selected].sum()
                stats[task, 2] = selected.sum()
        return {"loss": output.loss, "task_stats": stats}


def build(args, device):
    from types import SimpleNamespace
    from .initialization import construct
    from .stage1_source import restore_stage1
    from .contract import identity, PUBLISHED_CHECKPOINT_SHA256
    options = dict(vars(args), checkpoint=args.base_checkpoint)
    if identity(args.base_checkpoint)["sha256"] != PUBLISHED_CHECKPOINT_SHA256:
        raise ValueError("base checkpoint must match the published Samsone356M release")
    instance, audit = construct(SimpleNamespace(**options), device="cpu", dtype="float32")
    model = TrainingModel(instance.model)
    transfer = restore_stage1(model, args.checkpoint)
    audit.update(stage1_transfer=transfer, base_checkpoint_sha256=audit["checkpoint_sha256"],
                 checkpoint_sha256=transfer["source_identity"]["sha256"])
    model = model.to(device)
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items()
                   if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    gradients, roles = [], {"projector": 0., "final_norm": 0., "audio_layer2": 0., "audio_layer3": 0.,
                            **{f"layer{i}": 0. for i in range(32)}}
    grouped = {name: [] for name in PARAM_GROUPS}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:
                raise ValueError(f"frozen parameter acquired a gradient: {name}")
            continue
        if param.grad is None or param.grad.dtype != torch.float32:
            raise ValueError(f"missing/non-FP32 trainable gradient: {name}")
        gradients.append(param.grad)
        group = parameter_group(name)
        if group is None:
            raise ValueError(f"unrecognized trainable gradient: {name}")
        grouped[group].append(param.grad)
        if detailed:
            norm = float(torch.linalg.vector_norm(param.grad))
            if group == "audio_last2":
                roles["audio_layer" + name.removeprefix(AUDIO_PREFIX).split(".")[0]] += norm
            elif name.startswith("audio_lm.projector."):
                roles["projector"] += norm
            elif ".model.norm." in name:
                roles["final_norm"] += norm
            elif ".model.layers." in name:
                roles["layer" + name.split(".model.layers.", 1)[1].split(".")[0]] += norm
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise ValueError("nonfinite gradient norm; optimizer not advanced")
    if detailed and not all(value > 0 for value in roles.values()):
        raise ValueError(f"Whisper2+projector+all32 layers need nonzero task gradients: {roles}")
    group_norms = {name: float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(values)))) for name, values in grouped.items()}
    return {"l2": float(norm), "dtype": "float32", "roles": roles if detailed else None, "group_l2": group_norms}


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
            loss = model(batch)["loss"]
    finally:
        for handle in handles:
            handle.remove()
    if trace != list(range(32)):
        raise ValueError("native 32-layer trajectory differs")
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


def generation_probe(model, batch, tokenizer, max_new_tokens=256):
    """Greedy from audio+fixed prompt only; format is diagnostic, not a score."""
    if batch["task_ids"].numel() != 1 or not 1 <= max_new_tokens <= 512:
        raise ValueError("generation diagnostic requires batch1 and budget1..512")
    native = model.audio_lm
    prompt_length = int((batch["response_mask_batch"][0] == 0).nonzero()[-1]) + 1
    # Use the explicit seven-token prompt boundary, excluding any padding.
    if prompt_length != 7:
        raise ValueError("generation probe requires the fixed Stage2 prompt")
    post = {key: value[:, :prompt_length] for key, value in batch["post_audio_tokens_batch"].items()}
    with torch.inference_mode():
        audio, audio_mask = native.audio_encoder(batch["audio_features_batch"])
        audio, audio_mask = native.projector(audio, audio_mask)
        prefix, mask = native._combine_embeds_for_lm_input(audio, audio_mask, batch["metadata_batch"],
            native.text_model.get_embeddings_from_tokens(batch["pre_audio_tokens_batch"]["input_ids"]),
            batch["pre_audio_tokens_batch"]["attention_mask"], post,
            native.text_model.get_embeddings_from_tokens(post["input_ids"]), post["attention_mask"],
            response_mask_batch=None, max_tokens=None)
        if prefix.shape[1] != 59:
            raise ValueError("generation contains target leakage or wrong native prefix")
        ids = native.text_model.model.generate(inputs_embeds=prefix, attention_mask=mask,
            do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
            eos_token_id=0, pad_token_id=0, use_cache=True)[0].tolist()
    mapping = {int(k): int(v) for k, v in json.loads((ROOT / "samsone_stage1/prune_map.json").read_text()).items()}
    text = tokenizer.decode([mapping[value] for value in ids], skip_special_tokens=True).strip()
    match = re.fullmatch(r"<think>(.+?)</think><answer>(.+?)</answer>", text, flags=re.DOTALL)
    return {"prompt": PROMPT, "prefix_tokens": int(prefix.shape[1]), "max_new_tokens": max_new_tokens,
            "generated_tokens": len(ids), "eos_generated": 0 in ids, "budget_reached": len(ids) >= max_new_tokens and 0 not in ids,
            "text": text, "markers_complete": bool(match), "parsed_reply": match.group(2).strip() if match else None,
            "reference_target_used_as_input": False, "scope": "training-sample generation sanity, not held-out evaluation"}
