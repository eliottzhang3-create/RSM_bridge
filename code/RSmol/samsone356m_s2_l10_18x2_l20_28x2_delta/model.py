"""Frozen native32 + all-layer/per-pass LoRA, trainable projector, complete S2 CE."""
import torch
from torch import nn
from torch.nn import functional as F
from .adapters import AdapterConfig, MultiLoRALinear, expected_parameters, LORA_TARGETS
from .contract import (AUDIO_PREFIX, MAX_TOKENS, MAX_PADDED_TOKENS, BLOCK_SCHEDULE, STAGES)
from .recurrent import RecurrentDecoder, install


def trainable_name(name):
    return name.startswith("audio_lm.projector.") or (
        name.startswith("audio_lm.text_model.model.model.") and
        (".banks." in name or ".adapters." in name))


def parameter_group(name):
    if not trainable_name(name):
        return "frozen"
    no_decay = any(part in name for part in (".norm.", ".layer_norm.", "step_embeddings", "beta_logits")) or name.endswith(".bias")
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
                if 9 <= i < 18: wanted.add("stage1_loop")
                if 19 <= i < 28: wanted.add("stage2_loop")
                if set(module.banks) != wanted or module.active_bank != "primary":
                    raise ValueError("independent stage LoRA inventory changed")
        for stage,_,_ in STAGES:
            adapter = getattr(decoder.adapters,stage)
            if (adapter.beta_logits.shape != (1,1,decoder.config.hidden_size)
                    or adapter.step_embeddings.shape != (1,1,decoder.config.hidden_size)):
                raise ValueError("independent stage gate/step inventory changed")
        if {id(p) for p in decoder.adapters.stage1.parameters()} & {id(p) for p in decoder.adapters.stage2.parameters()}:
            raise ValueError("reentry parameters must be independent between stages")
        expected = expected_parameters(decoder.config.hidden_size, decoder.config.intermediate_size,
            decoder.layers[0].self_attn.k_proj.out_features, decoder.adapter_config)
        if counts["other"] + counts["no_decay"] != sum(expected.values()):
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
        question_lengths, suffix_lengths = batch["question_lengths"], batch["suffix_lengths"]
        if (bool((question_lengths+suffix_lengths+AUDIO_PREFIX > MAX_TOKENS).any())
                or bool((question_lengths <= 0).any()) or bool((suffix_lengths < 3).any())
                or question_lengths.shape != (b,) or suffix_lengths.shape != (b,)):
            raise ValueError("real sequence exceeds 500 or has invalid question/options lengths; no truncation")
        question_width, suffix_width = batch["question_ids"].shape[1], batch["suffix_ids"].shape[1]
        if question_width != int(question_lengths.max()) or suffix_width != int(suffix_lengths.max()):
            raise ValueError("collated segment widths differ from actual batch maxima")
        p = AUDIO_PREFIX + question_width
        if p+suffix_width > MAX_PADDED_TOKENS:
            raise ValueError("three-segment padded width exceeds guarded bound; no truncation")
        question_emb = native.text_model.get_embeddings_from_tokens(batch["question_ids"])
        suffix_emb = native.text_model.get_embeddings_from_tokens(batch["suffix_ids"])
        questions = torch.stack([F.pad(question_emb[i, :int(question_lengths[i])],
            (0,0,question_width-int(question_lengths[i]),0)) for i in range(b)])
        sep = native.sep_token.reshape(1,1,-1).expand(b,1,-1)
        embeddings = torch.cat((sep,projected,sep,questions,suffix_emb),dim=1)
        question_mask = torch.arange(question_width,device=embeddings.device)[None,:] >= question_width-question_lengths[:,None]
        suffix_mask = torch.arange(suffix_width,device=embeddings.device)[None,:] < suffix_lengths[:,None]
        mask = torch.cat((torch.ones(b,AUDIO_PREFIX,device=embeddings.device,dtype=torch.bool),
                          question_mask,suffix_mask),dim=1).long()
        response = batch["suffix_response"].bool()
        if (response.shape != suffix_mask.shape or bool((response & ~suffix_mask).any())
                or not bool(response.any(-1).all()) or bool(response[:,0].any())):
            raise ValueError("invalid complete answer supervision within options suffix")
        for i in range(b):
            target = batch["suffix_ids"][i,response[i]]
            first = int(torch.where(response[i])[0][0])
            if (first <= 0 or int(target[-1]) != 0 or int((target == 0).sum()) != 1
                    or not bool(response[i,first:int(suffix_lengths[i])].all())):
                raise ValueError("options/cue must precede complete contiguous answer with one EOS0")
        labels = F.pad(torch.where(response,batch["suffix_ids"],-100),(p,0),value=-100)
        return dict(inputs_embeds=embeddings,attention_mask=mask,labels=labels,options_prefix_length=p,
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
    audit.update(recurrence="L10-18 T2 audio-prefix and L20-28 T2 audio+question prefix/options+answer target; separate identity delta reentry",
                 logical_calls=50, attention_calls=50, ffn_calls=50, adapter_config=model.audio_lm.text_model.model.model.adapter_config.to_dict(),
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
        if (decoder.last_block_trace != BLOCK_SCHEDULE
                or len(decoder.last_cache_audit) != 36 or decoder.last_final_norm_calls != 1):
            raise ValueError("source sequential dual-stage trajectory failed")
        # Compare each supervised predecessor against a truncated, no-gold-
        # future input. Only two early positions are required per source.
        maximum = 0.
        for i in range(labels.shape[0]):
            start = int(torch.where(labels[i] != -100)[0][0])
            for end in (start, start+1):
                ref = decoder(inputs_embeds=args["inputs_embeds"][i:i+1, :end],
                    attention_mask=args["attention_mask"][i:i+1, :end], options_prefix_length=args["options_prefix_length"]).last_hidden_state
                got = model.audio_lm.text_model.model.lm_head(ref[:, -1])
                want = model.audio_lm.text_model.model.lm_head(whole[i:i+1, end-1])
                maximum = max(maximum, float((got-want).abs().max()))
                if not bool(torch.isfinite(got).all()):
                    raise ValueError("nonfinite source inference probe")
        return dict(status="PASS", full_answer_eos=True, block_calls=50, attention_calls=50, ffn_calls=50, stage1_cache_layers=9, stage2_cache_layers=9,
                    causality_numeric_max_abs=maximum, numeric_policy="diagnostic; mathematical parity tested offline")
