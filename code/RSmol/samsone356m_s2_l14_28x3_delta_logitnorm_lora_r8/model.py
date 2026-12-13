"""FP32 native AudioLM sequence/loss around the isolated recurrent decoder."""
from __future__ import annotations

import torch
from torch import nn

from .contract import MAX_TOKENS, SCHEDULE
from .recurrent import RecurrentDecoder, install

EMBEDDING_ALIASES = {"audio_lm.text_model." + name for name in
                     ("model.model.embed_tokens.weight", "model.lm_head.weight", "embedding_layer.weight")}


def trainable_name(name):
    return (name == "audio_lm.sep_token" or name.startswith(("audio_lm.projector.", "audio_lm.text_model."))) and name not in EMBEDDING_ALIASES


def parameter_group(name):
    if not trainable_name(name):
        return "frozen"
    if any(part in name for part in (".reentry.", ".lora_banks.")):
        return "gate"
    return "other"


class TrainingModel(nn.Module):
    def __init__(self, audio_lm):
        super().__init__()
        self.audio_lm = audio_lm.float()
        audio_lm.requires_grad_(False)
        audio_lm.sep_token.requires_grad_(True)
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
        counts = {"projector":0,"lm":0,"lora":0,"reentry":0,"sep":0,"frozen":0}
        for name, param in self.named_parameters():
            expected = trainable_name(name)
            if param.requires_grad != expected or param.dtype != torch.float32:
                raise ValueError(f"trainability/FP32 mismatch: {name}")
            role = ("lora" if ".lora_banks." in name else "reentry" if ".reentry." in name else "sep" if name=="audio_lm.sep_token" else
                    "projector" if name.startswith("audio_lm.projector.") else "lm" if expected else "frozen")
            counts[role] += param.numel()
        decoder = native.text_model.model.model
        width = native.text_model.model.config.hidden_size
        if (not isinstance(decoder, RecurrentDecoder) or len({id(x) for x in decoder.layers}) != 32
                or any(layer.self_attn.layer_idx != i for i, layer in enumerate(decoder.layers))):
            raise ValueError("recurrent module/gate/physical layer identity changed")
        if any(m.training for m in native.audio_encoder.modules()) or not native.sep_token.requires_grad:
            raise ValueError("encoder must remain eval and SEP trainable")
        if native.text_model.model.config.use_cache or native.text_model.model.is_gradient_checkpointing:
            raise ValueError("training cache/recomputation policy changed")
        if native.text_model.embedding_layer.weight is not native.text_model.model.lm_head.weight:
            raise ValueError("native embedding/head tie lost")
        if native.text_model.embedding_layer.weight.requires_grad:
            raise ValueError("native shared embedding/output head must stay frozen")
        from .adapters import audit as adapter_audit
        expected = adapter_audit(decoder)
        if any(counts[key]!=value for key,value in expected.items()):
            raise ValueError('adapter trainability inventory differs')
        return counts

    def sequence(self, batch):
        native = self.audio_lm
        post, pre = batch['post_audio_tokens_batch'], batch['pre_audio_tokens_batch']
        if bool(pre['attention_mask'].any()):
            raise ValueError('native S2 requires empty pretext')
        lengths = post['attention_mask'].sum(-1) + 52
        if bool((lengths > MAX_TOKENS).any()):
            raise ValueError('native500-token bound exceeded; truncation forbidden')
        if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):
            raise ValueError('this route requires FP32 with autocast disabled')
        audio, mask = native.audio_encoder(batch['audio_features_batch'])
        if audio.ndim != 3 or audio.shape[1] != 50:
            raise ValueError('native Whisper must produce50 audio tokens')
        audio, mask = native.projector(audio, mask)
        result = native._combine_embeds_for_lm_input(audio, mask, batch['metadata_batch'],
            native.text_model.get_embeddings_from_tokens(pre['input_ids']), pre['attention_mask'],
            post, native.text_model.get_embeddings_from_tokens(post['input_ids']), post['attention_mask'],
            response_mask_batch=batch['response_mask_batch'], max_tokens=None)
        x, attention, labels = result
        if not torch.equal(attention.sum(-1), lengths) or x.dtype != torch.float32:
            raise ValueError('native audio52/text sequence layout differs')
        return result

    @staticmethod
    def targets(labels, attention):
        mask = labels.ne(-100) & attention.bool()
        first = mask.long().argmax(-1)
        counts = mask.sum(-1)
        if not bool((counts >= 2).all()) or not bool((first >= 52).all()):
            raise ValueError('each answer requires first letter plus at least EOS')
        for i, start in enumerate(first.tolist()):
            end = int(attention[i].sum())
            if not bool(mask[i, start:end].all()) or bool(mask[i, :start].any()) or int(labels[i, end-1]) != 0:
                raise ValueError('contiguous original answer including EOS required')
        tail = mask.clone()
        tail[torch.arange(labels.shape[0], device=labels.device), first] = False
        return first, tail

    def forward(self, batch):
        from torch.nn import functional as F
        from .loss import letter_terms
        from .contract import NORM_THRESHOLD
        x, attention, labels = self.sequence(batch)
        first, tail = self.targets(labels, attention)
        ids, gold = batch['option_token_ids'], batch['gold_option_mask']
        first_gold = labels[torch.arange(labels.shape[0], device=labels.device), first]
        if not bool(((ids == first_gold[:, None]) & gold).any(-1).all()):
            raise ValueError('first supervised token is outside the original gold option set')
        lm = self.audio_lm.text_model.model
        states = lm.model.three_exits(x, attention)
        rows = torch.arange(x.shape[0], device=x.device)
        letter_logits = [lm.lm_head(h[rows, first-1]) for h in states[:2]]
        # Only supervised positions reach lm_head; the full coda still saw the
        # complete causal sequence. First-letter positions are absent here.
        b, target_position = tail.nonzero(as_tuple=True)
        t3_logits = lm.lm_head(torch.cat((states[2][rows, first-1], states[2][b, target_position-1])))
        letter_logits.append(t3_logits[:x.shape[0]])
        text_logits = t3_logits[x.shape[0]:]
        letter, metrics = letter_terms(letter_logits, batch['option_token_ids'], batch['gold_option_mask'])
        text = F.cross_entropy(text_logits, labels[b, target_position], reduction='sum')
        if not bool(torch.isfinite(letter).all()) or not bool(torch.isfinite(text)):
            raise ValueError('nonfinite split objective; optimizer must not advance')
        with torch.no_grad():
            norms = []
            valid = batch['option_token_ids'] >= 0
            for z in letter_logits:
                o = z.gather(1, batch['option_token_ids'].clamp_min(0))
                mean = (o*valid).sum(-1, keepdim=True)/valid.sum(-1, keepdim=True)
                norms.append(((o-mean)*valid).norm(dim=-1))
            ratio_sum, ratio_n = [], []
            for a, c in zip(norms, norms[1:]):
                good = a > NORM_THRESHOLD
                ratio_sum.append((c[good]/a[good]).sum())
                ratio_n.append(good.sum())
        return dict(letter_sums=letter, text_sum=text,
            samples=torch.tensor(x.shape[0], device=x.device), text_tokens=tail.sum(),
            raw_metrics_sums=metrics, ratio_sums=torch.stack(ratio_sum), ratio_counts=torch.stack(ratio_n))


def build(args, device):
    from .initialization import construct
    instance, audit = construct(args, device="cpu", dtype="float32")
    model = TrainingModel(instance.model).to(device)
    audit = {**audit, "recurrence": "L14-28 x3, shared identity delta projection/RMSNorm with gate logits -1/-2",
             "logical_layers_T3": 62, "formal_blocks": 70, "gate_parameters": 1920, "added_parameters": 4996800, "trainability": model.audit()}
    import json
    from pathlib import Path
    audit = json.loads(json.dumps(audit, default=lambda v: str(v) if isinstance(v, Path) else (_ for _ in ()).throw(TypeError(type(v).__name__))))
    return model, instance, audit


def frozen_digest(model):
    from samsone_stage1.runtime import tensor_fingerprint
    from .contract import digest
    return digest({n: tensor_fingerprint(p) for n, p in model.state_dict().items()
                   if not trainable_name(n)})


def gradient_audit(model, detailed=False):
    gradients, roles = [], {"projector":0.,"sep":0.,"final_norm":0.,
        "projection":0.,"reentry_norm":0.,"gate2":0.,"gate3":0.,
        "lora_A":0.,"lora_B":0.,"step_bias2":0.,"step_bias3":0.,
        **{f"layer{i}":0. for i in range(32)}}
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
            elif '.lora_banks.' in name:
                roles['lora_'+name.rsplit('.',1)[1]] += norm
            elif name=='audio_lm.sep_token':
                roles['sep'] += norm
            elif '.reentry.projection.' in name:
                roles['projection'] += norm
            elif '.reentry.norm.' in name:
                roles['reentry_norm'] += norm
            elif '.reentry.beta_logits.' in name:
                roles['gate'+name[-1]] += norm
            elif '.step_biases.' in name:
                roles['step_bias'+name[-1]] += norm
            elif ".model.layers." in name:
                roles["layer" + name.split(".model.layers.", 1)[1].split(".")[0]] += norm
            elif ".model.norm." in name:
                roles["final_norm"] += norm
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise ValueError("nonfinite gradient norm; optimizer not advanced")
    if detailed and not all(value > 0 for key,value in roles.items() if key!='lora_A'):
        raise ValueError(f"projector/all32 layers need nonzero task gradients: {roles}")
    return {"l2": float(norm), "dtype": "float32", "roles": roles if detailed else None}


def source_probe(model, batch):
    """Real source boundaries and all three causal first-letter readouts."""
    from .loss import objective
    native = model.audio_lm
    lm = native.text_model.model
    with torch.no_grad():
        x, mask, labels = model.sequence(batch)
        first, tail = model.targets(labels, mask)
        states = lm.model.three_exits(x, mask)
        for i, start in enumerate(first.tolist()):
            end = int(mask[i].sum())
            if not torch.equal(x[i, 0], native.sep_token) or not torch.equal(x[i, 51], native.sep_token):
                raise ValueError('original learned SEP positions differ')
            prefix = lm.model.three_exits(x[i:i+1, :start], mask[i:i+1, :start])
            altered = x[i:i+1, :end].clone()
            altered[:, start:] = 0
            future = lm.model.three_exits(altered, mask[i:i+1, :end])
            for t in range(3):
                want = lm.lm_head(states[t][i, start-1])
                for h in (prefix[t][0, -1], future[t][0, start-1]):
                    got = lm.lm_head(h)
                    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
                    if got.argmax() != want.argmax():
                        raise ValueError('future target leakage or prefix argmax difference')
        terms = model(batch)
        value = objective(terms, int(terms['samples']), int(terms['text_tokens']))
    return dict(loss=float(value), letter_ce=(terms['letter_sums']/terms['samples']).tolist(),
        text_ce=float(terms['text_sum']/terms['text_tokens']), remaining_tokens=int(tail.sum()),
        sequence_tokens=int(x.shape[1]), formal_blocks=70, gates=2, final_norm_calls=3,
        first_letter_and_text_disjoint=True, native_labels_eos_sep='PASS',
        all_three_prefix_and_future_causality='PASS', adapter_scope='pass2_pass3_only',
        exit_boundary='raw_Y1_Y2_Y3_before_next_reentry',reentry_residual='previous_pass_input')
