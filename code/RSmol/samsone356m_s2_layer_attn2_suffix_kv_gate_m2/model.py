"""Frozen native32, two-attention LoRA, sigmoid gates and full S2 answer CE."""
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import AdapterConfig, MultiLoRALinear, expected_parameters, LORA_TARGETS
from .contract import MAX_TOKENS, MAX_PADDED_TOKENS, SCHEDULE, LOOP_LAYERS, ATTENTION_SCHEDULE
from .recurrent import LayerAttentionDecoder, install


def trainable_name(name):
    return name.startswith("audio_lm.projector.") or (
        name.startswith("audio_lm.text_model.model.model.") and
        any(part in name for part in (".banks.primary.", ".banks.attn_t2.", ".attention_gate_logits.")))


def parameter_group(name):
    if not trainable_name(name):
        return "frozen"
    no_decay = any(part in name for part in (".norm.", ".layer_norm.")) or name.endswith(".bias")
    if name.startswith("audio_lm.projector."):
        return "projector_no_decay" if no_decay else "projector"
    return "no_decay" if ".attention_gate_logits." in name else "other"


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
        for module in decoder.layers.modules():
            if isinstance(module, MultiLoRALinear):
                module.train(mode)
                module.base.eval()
        return self

    def audit(self):
        native = self.audio_lm
        decoder = native.text_model.model.model
        if not isinstance(decoder, LayerAttentionDecoder) or len({id(x) for x in decoder.layers}) != 32:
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
                raise ValueError("physical layer/primary inventory changed")
            for parent, target in LORA_TARGETS:
                module = getattr(getattr(layer, parent), target)
                banks = {"primary", "attn_t2"} if i in LOOP_LAYERS and parent == "self_attn" else {"primary"}
                if set(module.banks) != banks or module.active_bank != "primary":
                    raise ValueError("attention/FFN LoRA bank inventory changed")
        expected = expected_parameters(decoder.config.hidden_size, decoder.config.intermediate_size,
            decoder.layers[0].self_attn.k_proj.out_features, decoder.adapter_config)
        if (counts["other"] != expected["primary_lora"] + expected["second_attention_lora"]
                or counts["no_decay"] != expected["attention_gates"]
                or set(decoder.attention_gate_logits) != {str(i) for i in LOOP_LAYERS}
                or any(p.shape != (1, 1, decoder.config.hidden_size) for p in decoder.attention_gate_logits.values())):
            raise ValueError("added parameter inventory differs")
        return dict(counts, trainable_total=sum(v for k, v in counts.items() if k != "frozen"),
                    frozen_original_trainable=0)

    def prepare_inputs(self, batch):
        from samsone.data.constants import AUDIO_TO_SAMPLE_ASSIGNMENT_KEY
        native = self.audio_lm
        b = batch["question_ids"].shape[0]
        mapping = batch["metadata_batch"][AUDIO_TO_SAMPLE_ASSIGNMENT_KEY]
        if not torch.equal(mapping, torch.arange(b, device=mapping.device)):
            raise ValueError("one audio per S2 sample, in batch order, is required")
        with torch.no_grad():
            audio, audio_mask = native.audio_encoder(batch["audio_features_batch"])
        projected, audio_mask = native.projector(audio, audio_mask)
        if projected.shape[1] != 50 or not bool(audio_mask.bool().all()):
            raise ValueError("native audio50 and full Whisper mask required")
        qlengths, slengths = batch["question_lengths"], batch["suffix_lengths"]
        if bool((qlengths + slengths + 52 > MAX_TOKENS).any()) or bool((qlengths <= 0).any()) or bool((slengths <= 0).any()):
            raise ValueError("real sequence exceeds 500 or has empty segments; no truncation")
        p = int(qlengths.max()) + 52
        s = batch["suffix_ids"].shape[1]
        if p + s > MAX_PADDED_TOKENS:
            raise ValueError("split-padded width exceeds guarded bound; no truncation")
        qemb = native.text_model.get_embeddings_from_tokens(batch["question_ids"])
        semb = native.text_model.get_embeddings_from_tokens(batch["suffix_ids"])
        sep = native.sep_token.reshape(1, -1)
        prefixes = [F.pad(torch.cat((sep, projected[i], sep, qemb[i, :int(qlengths[i])]), dim=0),
                          (0, 0, p-52-int(qlengths[i]), 0)) for i in range(b)]
        embeddings = torch.cat((torch.stack(prefixes), semb), dim=1)
        prefix_mask = torch.arange(p, device=embeddings.device)[None, :] >= (p-52-qlengths[:, None])
        suffix_mask = torch.arange(s, device=embeddings.device)[None, :] < slengths[:, None]
        mask = torch.cat((prefix_mask, suffix_mask), dim=1).long()
        response = batch["suffix_response"].bool()
        if response.shape != suffix_mask.shape or bool((response & ~suffix_mask).any()) or not bool(response.any(-1).all()):
            raise ValueError("invalid answer supervision mask")
        for i in range(b):
            target = batch["suffix_ids"][i, response[i]]
            first = int(torch.where(response[i])[0][0])
            if (int(target[-1]) != 0 or int((target == 0).sum()) != 1
                    or not bool(response[i, first:int(slengths[i])].all())):
                raise ValueError("complete contiguous answer must end with exactly one supervised EOS0")
        labels = F.pad(torch.where(response, batch["suffix_ids"], -100), (p, 0), value=-100)
        return dict(inputs_embeds=embeddings, attention_mask=mask, labels=labels, prefix_length=p,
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
    audit.update(architecture="native32; selected17 suffix attention repeat; first prefix KV; one FFN",
                 logical_calls=32, attention_calls=49, ffn_calls=32, selected_layers_zero_based=list(LOOP_LAYERS),
                 adapter_config=model.audio_lm.text_model.model.model.adapter_config.to_dict(),
                 primary_initialization_sha256=primary_digest(model),
                 trainability=model.audit())
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items() if not trainable_name(n)})


def primary_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items() if ".banks.primary." in n})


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
                initialization_policy="LoRA B/projector/gate task paths active on update1; A task gradient zero with B0 then learns; prefix KV graph attached")


def source_probe(model, batch):
    with torch.no_grad():
        args = model.prepare_inputs(batch)
        labels = args.pop("labels")
        decoder = model.audio_lm.text_model.model.model
        whole = decoder(**args).last_hidden_state
        if (decoder.last_layer_trace != SCHEDULE or decoder.last_final_norm_calls != 1
                or decoder.last_attention_trace != ATTENTION_SCHEDULE or len(decoder.last_cache_audit) != 34):
            raise ValueError("source layer-local attention trajectory failed")
        # Compare each supervised predecessor against a truncated, no-gold-
        # future input. Only two early positions are required per source.
        maximum = 0.
        for i in range(labels.shape[0]):
            start = int(torch.where(labels[i] != -100)[0][0])
            for end in (start, start+1):
                ref = decoder(inputs_embeds=args["inputs_embeds"][i:i+1, :end],
                    attention_mask=args["attention_mask"][i:i+1, :end], prefix_length=args["prefix_length"]).last_hidden_state
                got = model.audio_lm.text_model.model.lm_head(ref[:, -1])
                want = model.audio_lm.text_model.model.lm_head(whole[i:i+1, end-1])
                maximum = max(maximum, float((got-want).abs().max()))
                if not bool(torch.isfinite(got).all()):
                    raise ValueError("nonfinite source inference probe")
        return dict(status="PASS", full_answer_eos=True, block_calls=32, attention_calls=49, ffn_calls=32, prefix_cache_layers=17,
                    causality_numeric_max_abs=maximum, numeric_policy="diagnostic; mathematical parity tested offline")
