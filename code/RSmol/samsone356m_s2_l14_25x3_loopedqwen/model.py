"""Only added adapter/LoRA parameters train; native sequence and loss are reused."""
from __future__ import annotations
import torch
from torch import nn
from .adapters import AdapterConfig, LoRALinear, expected_parameters
from .contract import MAX_TOKENS, SCHEDULE
from .recurrent import RecurrentDecoder, install

ADAPTER_PREFIX = "audio_lm.text_model.model.model.adapters."


def trainable_name(name):
    return name.startswith(ADAPTER_PREFIX) or (
        name.startswith("audio_lm.text_model.model.model.layers.") and
        name.endswith((".lora_a", ".lora_b", ".pass_delta", ".rem_delta")))


def parameter_group(name):
    if not trainable_name(name):
        return "frozen"
    # All groups share the same LR; only decay differs.
    return "no_decay" if any(part in name for part in
        (".norm", "g_state", "g_mix", "gamma", "delta_kappa", "dkappa_", "pass_delta", "rem_delta")) else "other"


class TrainingModel(nn.Module):
    def __init__(self, audio_lm, cfg=AdapterConfig()):
        super().__init__()
        self.audio_lm = audio_lm.float()
        audio_lm.requires_grad_(False)
        self._original_parameter_ids = {id(p) for p in audio_lm.parameters()}
        audio_lm.text_model.model.config.use_cache = False
        audio_lm.text_model.model.gradient_checkpointing_disable()
        install(audio_lm.text_model.model, cfg)
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        native = self.audio_lm
        native.eval()  # In particular, original projector dropout is disabled.
        decoder = native.text_model.model.model
        decoder.adapters.train(mode)
        for module in decoder.layers.modules():
            if isinstance(module, LoRALinear):
                module.train(mode)
                module.base.eval()
        return self

    def audit(self):
        native, ids = self.audio_lm, set()
        decoder = native.text_model.model.model
        if not isinstance(decoder, RecurrentDecoder) or len(decoder.layers) != 32:
            raise ValueError("full native 32-layer frozen-adapter LM required")
        counts = {"original_trainable": 0, "adapters": 0, "lora": 0, "frozen": 0}
        for name, param in self.named_parameters():
            ids.add(id(param))
            expected = trainable_name(name)
            if param.requires_grad != expected or param.dtype != torch.float32:
                raise ValueError(f"trainability/FP32 mismatch: {name}")
            if expected and id(param) in self._original_parameter_ids:
                raise ValueError(f"original parameter was unfrozen: {name}")
            counts["adapters" if name.startswith(ADAPTER_PREFIX) else "lora" if expected else "frozen"] += param.numel()
        if not self._original_parameter_ids.issubset(ids):
            raise ValueError("an original Parameter object was removed/replaced")
        if len({id(x) for x in decoder.layers}) != 32:
            raise ValueError("physical layers must be distinct, reused only through the schedule")
        for i, layer in enumerate(decoder.layers):
            if layer.self_attn.layer_idx != i:
                raise ValueError("native layer identity changed")
            wrappers = [m for m in layer.modules() if isinstance(m, LoRALinear)]
            if len(wrappers) != (6 if 13 <= i < 25 + min(decoder.adapter_config.coda_lora_layers,7) else 0):
                raise ValueError("LoRA must cover six projections of core and selected coda layers")
            if any(m.conditioned != (i < 25) for m in wrappers):
                raise ValueError("core requires pass scales, coda must not have them")
            if any(m._context != (False,None,None) for m in wrappers):
                raise ValueError("LoRA pass context leaked out of forward")
        cfg = decoder.adapter_config
        expected = expected_parameters(native.text_model.model.config.hidden_size,
            native.text_model.model.config.intermediate_size,
            decoder.layers[13].self_attn.k_proj.out_features, cfg)
        if counts["lora"] != sum(v for k,v in expected.items() if k.startswith("core_lora") or k.startswith("coda_lora")) or counts["adapters"] != expected["workspace_entry"]+expected["mixers12"]:
            raise ValueError("added parameter inventory differs from the architecture")
        if any(m.training for m in native.audio_encoder.modules()) or any(m.training for m in native.projector.modules()):
            raise ValueError("original audio encoder/projector must stay eval")
        if native.text_model.model.config.use_cache or native.text_model.model.is_gradient_checkpointing:
            raise ValueError("cache/recomputation policy changed")
        if native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight:
            raise ValueError("native embedding/head tie lost")
        return {**counts, "new_total": counts["adapters"] + counts["lora"]}

    def prepare_inputs(self, batch):
        """Native frozen frontend; final Whisper output only, no intermediate hooks."""
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        native = self.audio_lm
        mapping = batch["metadata_batch"][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]
        size = batch["post_audio_tokens_batch"]["input_ids"].shape[0]
        if not torch.equal(mapping, torch.arange(size, device=mapping.device)):
            raise ValueError("this S2 route requires one audio per sample in batch order")
        pre, post = batch["pre_audio_tokens_batch"], batch["post_audio_tokens_batch"]
        if pre["attention_mask"].numel():
            raise ValueError("native S2 pre-audio text must be empty")
        if bool((post["attention_mask"].sum(-1)+52 > MAX_TOKENS).any()):
            raise ValueError("native 500-token bound exceeded; truncation forbidden")
        with torch.no_grad():
            audio, mask = native.audio_encoder(batch["audio_features_batch"])
            projected, mask = native.projector(audio, mask)
            if projected.shape[1] != 50 or not bool(mask.bool().all()):
                raise ValueError("native audio50/full padded Whisper mask required")
            embeds, attention, labels = native._combine_embeds_for_lm_input(
                projected, mask, batch["metadata_batch"],
                native.text_model.get_embeddings_from_tokens(pre["input_ids"]), pre["attention_mask"],
                post, native.text_model.get_embeddings_from_tokens(post["input_ids"]),
                post["attention_mask"], batch["response_mask_batch"], MAX_TOKENS)
        return {"inputs_embeds": embeds, "attention_mask": attention, "labels": labels, "use_cache": False}

    def forward(self, batch):
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("this route requires FP32 with autocast disabled")
        output = self.audio_lm.text_model.model(**self.prepare_inputs(batch))
        if output.logits.dtype != torch.float32 or output.loss.dtype != torch.float32:
            raise ValueError("native forward/loss must remain FP32")
        if not bool(torch.isfinite(output.loss)):
            raise ValueError("nonfinite native answer-only CE")
        return output.loss


def build(args, device):
    from .initialization import construct
    instance, audit = construct(args, device="cpu", dtype="float32")
    model = TrainingModel(instance.model).to(device)
    audit = {**audit, "recurrence": "LoopQwen gated_workspace: whole sequence, first core frozen, two adapted passes, coda LoRA",
             "logical_layers": 56, "adapter_config": AdapterConfig().to_dict(), "trainability": model.audit()}
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items() if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    gradients, roles = [], {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            if param.grad is not None:
                raise ValueError(f"frozen parameter acquired a gradient: {name}")
            continue
        if param.grad is None or param.grad.dtype != torch.float32:
            raise ValueError(f"missing/non-FP32 trainable gradient: {name}")
        gradients.append(param.grad)
        if detailed:
            roles[name] = float(param.grad.norm())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise ValueError("nonfinite gradient norm; optimizer not advanced")
    if detailed and not float(norm) > 0:
        raise ValueError("all added parameter gradients are zero")
    # Zero task gradients behind zero entry/mixer gates and LoRA A/scales are expected
    # on update1. Missing gradients are an error; legitimate zeros are recorded.
    return {"l2": float(norm), "dtype": "float32", "roles": roles if detailed else None}


def source_probe(model, batch):
    native = model.audio_lm
    lm, trace = native.text_model.model, []
    old_collect = lm.model.collect_diagnostics
    lm.model.collect_diagnostics = True
    handles = [layer.register_forward_pre_hook(lambda _m, _v, i=i: trace.append(i))
               for i, layer in enumerate(lm.model.layers)]
    try:
        with torch.no_grad():
            args = model.prepare_inputs(batch)
            loss = lm(**args).loss
            diagnostics = lm.model.last_diagnostics
            lora_trace = lm.model.last_lora_trace
    finally:
        lm.model.collect_diagnostics = old_collect
        for handle in handles:
            handle.remove()
    decoder = lm.model
    if (trace != list(SCHEDULE) or decoder.last_entry_trace != ((2,0,1),(3,1,0)) or len(decoder.last_mixer_trace) != 24
            or decoder.last_final_norm_calls != 1):
        raise ValueError("recurrent entry/mixer trajectory differs")
    labels, embeddings, mask = (args[k] for k in ("labels", "inputs_embeds", "attention_mask"))
    for i in range(labels.shape[0]):
        length = int(mask[i].sum())
        gold = batch["post_audio_tokens_batch"]["input_ids"][i][batch["response_mask_batch"][i].bool()]
        start = length - gold.numel()
        if (start < 52 or labels[i, :start].ne(-100).any() or labels[i, length:].ne(-100).any()
                or not torch.equal(labels[i, start:length], gold) or int(gold[-1]) != 0
                or not torch.equal(embeddings[i, 0], native.sep_token)
                or not torch.equal(embeddings[i, 51], native.sep_token)):
            raise ValueError("native labels/SEP/EOS mismatch")
        def predict(end, values=embeddings):
            return lm(inputs_embeds=values[i:i+1, :end], attention_mask=mask[i:i+1, :end],
                      use_cache=False).logits
        with torch.no_grad():
            whole = predict(length)
            for end in (start, min(start+1, length)):
                first = predict(end)[:, -1]
                torch.testing.assert_close(first, whole[:, end-1], rtol=1e-4, atol=1e-4)
                if not torch.equal(first.argmax(-1), whole[:, end-1].argmax(-1)):
                    raise ValueError("training/inference prefix argmax mismatch")
            altered = embeddings.clone()
            altered[i, start+1:] = 0
            future = predict(length, altered)
            torch.testing.assert_close(future[:, :start+1], whole[:, :start+1], rtol=0, atol=0)
    return {"loss": float(loss), "layer_trace": trace, "entry_trace": [2, 3],
            "lora_trace": list(lora_trace), "diagnostics": diagnostics,
            "scope": "entire sequence", "mixer_calls": 24, "final_norm_calls": 1,
            "native_labels_eos_sep": "PASS", "prefix_logits_and_future_causality": "PASS"}
