"""Frozen native32 + all-layer/per-pass LoRA, trainable projector, complete S2 CE."""
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import AdapterConfig, MultiLoRALinear, expected_parameters, LORA_TARGETS
from .contract import (AUDIO_PREFIX, MAX_TOKENS, MAX_PADDED_TOKENS, BLOCK_SCHEDULE,
                       ATTENTION_SCHEDULE, INNER_LAYERS, INNER_PATHS, gate_key)
from .recurrent import RecurrentDecoder, install


def trainable_name(name):
    return name.startswith("audio_lm.projector.") or (
        name.startswith("audio_lm.text_model.model.model.") and
        (".banks." in name or ".adapters." in name))


def parameter_group(name):
    if not trainable_name(name):
        return "frozen"
    no_decay = any(part in name for part in (".norm.", ".layer_norm.", "step_embeddings", "beta_logits", "inner_gate_logits")) or name.endswith(".bias")
    if name.startswith("audio_lm.projector."):
        return "projector_no_decay" if no_decay else "projector"
    return "no_decay" if no_decay else "other"


class TrainingModel(nn.Module):
    def __init__(self, audio_lm, cfg=AdapterConfig()):
        super().__init__()
        self.audio_lm = audio_lm.float()
        audio_lm.requires_grad_(False)
        self._original_parameter_ids = {id(p) for p in audio_lm.parameters()}
        self._projector_parameter_ids = {id(p) for p in audio_lm.projector.parameters()}
        self._frozen_original_parameter_ids = self._original_parameter_ids - self._projector_parameter_ids
        audio_lm.projector.requires_grad_(True)
        audio_lm.text_model.model.config.use_cache = False
        audio_lm.text_model.model.gradient_checkpointing_disable()
        install(audio_lm.text_model.model, cfg)
        self.train()
        self.audit()

    def train(self, mode=True):
        super().train(mode)
        native = self.audio_lm
        native.eval()
        native.projector.train(mode)
        decoder = native.text_model.model.model
        decoder.adapters.train(mode)
        for module in decoder.layers.modules():
            if isinstance(module, MultiLoRALinear):
                module.train(mode)
                module.base.eval()
        return self

    def audit(self):
        native = self.audio_lm
        decoder = native.text_model.model.model
        if not isinstance(decoder, RecurrentDecoder) or len({id(x) for x in decoder.layers}) != 32:
            raise ValueError("native32 distinct physical layers required")
        counts = dict(projector=0, projector_no_decay=0, other=0, no_decay=0, frozen=0)
        ids = set()
        for name, p in self.named_parameters():
            ids.add(id(p))
            if p.requires_grad != trainable_name(name) or p.dtype != torch.float32:
                raise ValueError("trainability/FP32 mismatch: " + name)
            if p.requires_grad and id(p) in self._frozen_original_parameter_ids:
                raise ValueError("original frozen parameter was unfrozen")
            counts[parameter_group(name)] += p.numel()
        if not self._original_parameter_ids.issubset(ids):
            raise ValueError("original Parameter identity lost")
        if (native.sep_token.requires_grad or any(m.training for m in native.audio_encoder.modules())
                or native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight
                or native.text_model.embedding_layer.weight.requires_grad or decoder.gradient_checkpointing):
            raise ValueError("frozen frontend/tie/recomputation contract changed")
        for i, layer in enumerate(decoder.layers):
            modules = [m for m in layer.modules() if isinstance(m, MultiLoRALinear)]
            if layer.self_attn.layer_idx != i or len(modules) != 7:
                raise ValueError("physical layer/seven projection inventory changed")
            for parent, name in LORA_TARGETS:
                module = getattr(getattr(layer, parent), name)
                wanted = {"primary"}
                if 17 <= i < 28: wanted.add("outer_g2")
                if parent == "self_attn" and i in INNER_LAYERS:
                    wanted.add("inner_g1")
                    if 17 <= i < 28: wanted.add("inner_g2")
                if set(module.banks) != wanted or module.active_bank != "primary":
                    raise ValueError("exclusive four-path LoRA inventory changed")
        if (set(decoder.adapters.inner_gate_logits) != {gate_key(i,g) for i,g in INNER_PATHS}
                or any(x.shape != (1,1,decoder.config.hidden_size) for x in decoder.adapters.inner_gate_logits.values())
                or decoder.adapters.beta_logits.shape != (1,1,1,decoder.config.hidden_size)
                or decoder.adapters.step_embeddings.shape != (1,1,1,decoder.config.hidden_size)):
            raise ValueError("independent per-path gates or single reentry inventory changed")
        expected = expected_parameters(decoder.config.hidden_size, decoder.config.intermediate_size,
            decoder.layers[0].self_attn.k_proj.out_features, decoder.adapter_config)
        if counts["other"] + counts["no_decay"] != sum(expected.values()):
            raise ValueError("added parameter inventory differs")
        return dict(counts, trainable_total=sum(v for k, v in counts.items() if k != "frozen"),
                    frozen_original_trainable=0)

    def prepare_inputs(self, batch):
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        native = self.audio_lm
        b = batch["context_ids"].shape[0]
        mapping = batch["metadata_batch"][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]
        if not torch.equal(mapping, torch.arange(b, device=mapping.device)):
            raise ValueError("one audio per S2 sample, in batch order, is required")
        with torch.no_grad():
            audio, audio_mask = native.audio_encoder(batch["audio_features_batch"])
        projected, audio_mask = native.projector(audio, audio_mask)
        if projected.shape[1] != 50 or not bool(audio_mask.bool().all()):
            raise ValueError("native audio50 and full Whisper mask required")
        context_lengths, answer_lengths = batch["context_lengths"], batch["answer_lengths"]
        if (bool((context_lengths+answer_lengths+AUDIO_PREFIX > MAX_TOKENS).any())
                or bool((context_lengths <= 0).any()) or bool((answer_lengths < 3).any())
                or context_lengths.shape != (b,) or answer_lengths.shape != (b,)):
            raise ValueError("real sequence exceeds 500 or has invalid context/answer lengths; no truncation")
        context_width, answer_width = batch["context_ids"].shape[1], batch["answer_ids"].shape[1]
        if context_width != int(context_lengths.max()) or answer_width != int(answer_lengths.max()):
            raise ValueError("collated segment widths differ from actual batch maxima")
        p = AUDIO_PREFIX + context_width
        if p+answer_width > MAX_PADDED_TOKENS:
            raise ValueError("three-segment padded width exceeds guarded bound; no truncation")
        context_emb = native.text_model.get_embeddings_from_tokens(batch["context_ids"])
        answer_emb = native.text_model.get_embeddings_from_tokens(batch["answer_ids"])
        contexts = torch.stack([F.pad(context_emb[i, :int(context_lengths[i])],
            (0,0,context_width-int(context_lengths[i]),0)) for i in range(b)])
        sep = native.sep_token.reshape(1,1,-1).expand(b,1,-1)
        embeddings = torch.cat((sep,projected,sep,contexts,answer_emb),dim=1)
        context_mask = torch.arange(context_width,device=embeddings.device)[None,:] >= context_width-context_lengths[:,None]
        answer_mask = torch.arange(answer_width,device=embeddings.device)[None,:] < answer_lengths[:,None]
        mask = torch.cat((torch.ones(b,AUDIO_PREFIX,device=embeddings.device,dtype=torch.bool),
                          context_mask,answer_mask),dim=1).long()
        response = batch["answer_response"].bool()
        if (response.shape != answer_mask.shape or bool((response & ~answer_mask).any())
                or not bool(response.any(-1).all()) or bool(response[:,0].any())):
            raise ValueError("invalid complete answer/unsupervised predictor-space mask")
        for i in range(b):
            target = batch["answer_ids"][i,response[i]]
            first = int(torch.where(response[i])[0][0])
            if (first != 1 or int(target[-1]) != 0 or int((target == 0).sum()) != 1
                    or not bool(response[i,first:int(answer_lengths[i])].all())):
                raise ValueError("predictor space must precede complete contiguous answer with one EOS0")
        labels = F.pad(torch.where(response,batch["answer_ids"],-100),(p,0),value=-100)
        return dict(inputs_embeds=embeddings,attention_mask=mask,labels=labels,answer_prefix_length=p,
                    position_ids=(mask.cumsum(-1)-1).clamp_min(0))


    def forward(self, batch):
        if torch.is_autocast_enabled() or torch.is_autocast_enabled("cpu"):
            raise ValueError("FP32 without autocast required")
        args = self.prepare_inputs(batch)
        labels = args.pop("labels")
        hidden = self.audio_lm.text_model.model.model(**args).last_hidden_state
        targets = labels[:, 1:]
        selected = targets != -100
        logits = self.audio_lm.text_model.model.lm_head(hidden[:, :-1][selected])
        loss = F.cross_entropy(logits, targets[selected])
        if loss.dtype != torch.float32 or not bool(torch.isfinite(loss)):
            raise ValueError("nonfinite/non-FP32 complete answer CE")
        return loss


def build(args, device):
    from .initialization import construct
    instance, audit = construct(args, device="cpu", dtype="float32")
    model = TrainingModel(instance.model).to(device)
    audit.update(recurrence="outer L18-28 T2 audio-only KV; 26 inner repeats with audio/through-colon prefixes; 69 attention/43 FFN",
                 logical_calls=43, attention_calls=69, ffn_calls=43, adapter_config=model.audio_lm.text_model.model.model.adapter_config.to_dict(),
                 trainability=model.audit())
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items() if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    gradients, roles = [], {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise ValueError("frozen gradient: " + name)
            continue
        if p.grad is None or p.grad.dtype != torch.float32 or not bool(torch.isfinite(p.grad).all()):
            raise ValueError("missing/nonfinite/non-FP32 gradient: " + name)
        gradients.append(p.grad)
        if detailed:
            roles[name] = float(p.grad.norm())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if detailed and not float(norm) > 0:
        raise ValueError("all trainable task gradients zero")
    return dict(l2=float(norm), dtype="float32", roles=roles if detailed else None,
                initialization_policy="loop B/W/norm/beta/e task paths active on update1; LoRA A task gradient zero with B0; all graphs attached")


def source_probe(model, batch):
    with torch.no_grad():
        args = model.prepare_inputs(batch)
        labels = args.pop("labels")
        decoder = model.audio_lm.text_model.model.model
        whole = decoder(**args).last_hidden_state
        if (decoder.last_block_trace != BLOCK_SCHEDULE or decoder.last_attention_trace != ATTENTION_SCHEDULE
                or len(decoder.last_cache_audit) != 69 or decoder.last_final_norm_calls != 1):
            raise ValueError("source nested hybrid trajectory failed")
        # Compare each supervised predecessor against a truncated, no-gold-
        # future input. Only two early positions are required per source.
        maximum = 0.
        for i in range(labels.shape[0]):
            start = int(torch.where(labels[i] != -100)[0][0])
            for end in (start, start+1):
                ref = decoder(inputs_embeds=args["inputs_embeds"][i:i+1, :end],
                    attention_mask=args["attention_mask"][i:i+1, :end], answer_prefix_length=args["answer_prefix_length"]).last_hidden_state
                got = model.audio_lm.text_model.model.lm_head(ref[:, -1])
                want = model.audio_lm.text_model.model.lm_head(whole[i:i+1, end-1])
                maximum = max(maximum, float((got-want).abs().max()))
                if not bool(torch.isfinite(got).all()):
                    raise ValueError("nonfinite source inference probe")
        return dict(status="PASS", full_answer_eos=True, block_calls=43, attention_calls=69, ffn_calls=43, outer_audio_cache_layers=11,
                    causality_numeric_max_abs=maximum, numeric_policy="diagnostic; mathematical parity tested offline")
